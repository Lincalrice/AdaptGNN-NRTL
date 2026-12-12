"""Frozen ChemBERTa features and multicomponent HANNA prediction."""
import re

import numpy as np
import pandas as pd
import torch

from Data.dataset import TielineDataset, nrtl_collate_fn
from Model.hanna import HANNA_Multicomponent
from .common import CONFIGS, prediction_frame, read_json


def scaled(array, spec):
    return ((np.asarray(array) - spec["mean"]) / spec["scale"]).astype(np.float32)


def component_smiles(frames):
    return {s for frame in frames for col in frame if re.fullmatch(r"component_\d+_smiles", col)
            for s in frame[col].dropna().unique()}


def fit_scalers(frames, raw, mapping):
    from sklearn.preprocessing import StandardScaler
    temperatures = np.concatenate([f.temperature_K.to_numpy(np.float64) for f in frames])
    canonical = {mapping[s]: raw[s] for s in component_smiles(frames)}
    temp = StandardScaler().fit(temperatures.reshape(-1, 1))
    emb = StandardScaler().fit(np.stack([canonical[key] for key in sorted(canonical)]))
    return {name: {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
            for name, scaler in [("temperature_scaler", temp), ("embedding_scaler", emb)]}


def molecular_embeddings(frames, path, encoder, device):
    if path:
        with np.load(path, allow_pickle=False) as features:
            raw = dict(zip(features["canonical"].tolist(), features["embeddings"], strict=True))
            mapping = dict(zip(features["original"].tolist(), features["mapped"].tolist(), strict=True))
            return {s: raw[c] for s, c in mapping.items()}, mapping
    if encoder is None:
        raise ValueError("Specify --embeddings or --encoder for HANNA")
    from transformers import AutoModel
    from tokenizers import Tokenizer, Regex
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Split

    from rdkit import Chem
    names = component_smiles(frames)
    map_path = encoder / "canonical_smiles.json"
    mapping = read_json(map_path) if map_path.is_file() else {}
    for s in names - mapping.keys():
        mapping[s] = Chem.MolToSmiles(Chem.MolFromSmiles(s))
    canonical = sorted({mapping[s] for s in names})
    model = AutoModel.from_pretrained(str(encoder), local_files_only=True).to(device).eval()
    tok = Tokenizer(WordLevel.from_file(str(encoder / "vocab.json"), unk_token="[UNK]"))
    tok.pre_tokenizer = Split(pattern=Regex(r"\[(.*?)\]|Br|Cl|."), behavior="isolated")
    vectors = {}
    for start in range(0, len(canonical), 32):
        chunk = canonical[start:start + 32]
        tokens = [[12, *tok.encode(s).ids[:510], 13] for s in chunk]
        ids = torch.tensor([x + [0] * (512 - len(x)) for x in tokens], device=device)
        with torch.no_grad():
            values = model(input_ids=ids, attention_mask=ids.ne(0).long())["last_hidden_state"][:, 0, :]
        vectors.update(zip(chunk, values.cpu().numpy()))
    return {s: vectors[mapping[s]] for s in names}, mapping


class HannaTielines(TielineDataset):
    """Use the common endpoint parser with molecular embeddings in place of graphs."""

    def __init__(self, frame):
        self.df = frame.reset_index(drop=True)
        self._components_by_payload = {}
        self._component_graphs_by_payload = {}

    def _component_graphs(self, components):
        return []


def groups(frame, raw, scales):
    vectors = {s: scaled(v, scales["embedding_scaler"]) for s, v in raw.items()}
    for n, group in frame.groupby("n_components", sort=True):
        n = int(n)
        smiles = group[[f"component_{i}_smiles" for i in range(1, n + 1)]]
        embeddings = torch.from_numpy(np.stack([[vectors[s] for s in row]
                                                for row in smiles.itertuples(index=False, name=None)]))
        if "ln_gamma" in group:
            x = torch.from_numpy(group[[f"component_{i}_x" for i in range(1, n + 1)]].to_numpy(np.float32, copy=True))
            batch = dict(composition_x=x, component_mask=torch.ones_like(x, dtype=torch.bool),
                         target_ln_gamma=torch.from_numpy(group.ln_gamma.to_numpy(np.float32, copy=True)),
                         target_component_index=torch.from_numpy(group.target_component_index.to_numpy(np.int64, copy=True)))
            task = "activity_coefficient"
            temperatures = group[["temperature_K"]].to_numpy(np.float64)
        else:
            dataset = HannaTielines(group)
            pieces = {}
            for start in range(0, len(dataset), 256):
                block = nrtl_collate_fn([dataset[i] for i in range(start, min(start + 256, len(dataset)))])
                for key, value in block.items():
                    if torch.is_tensor(value) and (key.startswith(("phase1_", "phase2_", "endpoint_", "feed_"))
                                                   or key == "component_mask"):
                        pieces.setdefault(key, []).append(value)
            batch = {k: torch.cat(values) for k, values in pieces.items()}
            task = "tieline_equilibrium"
            temperatures = group[["temperature_K"]].to_numpy(np.float32)
        batch.update(temperature=torch.from_numpy(scaled(temperatures, scales["temperature_scaler"])),
                     embeddings=embeddings)
        yield task, group.sample_id.tolist(), batch


def predict_activity(frame, raw, scales, model, device):
    records = []
    model.eval().requires_grad_(False)
    for _, ids, batch in groups(frame, raw, scales):
        for start in range(0, len(ids), 16):
            sl = slice(start, start + 16)
            with torch.enable_grad():
                gamma, _ = model(batch["temperature"][sl].to(device),
                                 batch["composition_x"][sl, :-1].contiguous().to(device),
                                 batch["embeddings"][sl].to(device))
                index = batch["target_component_index"][sl, None].to(device)
                values = gamma.gather(1, index).squeeze(1).detach().cpu().numpy()
            records.extend(zip(ids[sl], values))
    predictions = pd.Series(dict(records)).loc[frame.sample_id].to_numpy()
    return prediction_frame(frame, predictions)


def predict(frame, checkpoint, embeddings, encoder, device, evaluation="equilibrium"):
    from .hanna_loss import begin_batch, loss_sums
    scales = read_json(checkpoint / "scalers.json")
    raw, _ = molecular_embeddings([frame], embeddings, encoder, device)
    model = HANNA_Multicomponent(**read_json(CONFIGS / "hanna_model.json")).to(device)
    model.load_state_dict(torch.load(checkpoint / "best_model.pt", map_location=device, weights_only=True))
    if evaluation == "equilibrium":
        if "ln_gamma" in frame:
            return predict_activity(frame, raw, scales, model, device)
        from .hanna_equilibrium import predict_tielines
        return predict_tielines(model, frame, raw, scales, torch.device(device))
    begin_batch(model, training=False)
    recipe = read_json(CONFIGS / "hanna.json")["fixed"]
    result = []
    for task, ids, tensors in groups(frame, raw, scales):
        step = 512 if task == "activity_coefficient" else recipe["microbatch_size"]
        for start in range(0, len(ids), step):
            batch = {k: v[start:start + step].to(device) for k, v in tensors.items()}
            batch.update(task_type=task, sample_id=ids[start:start + step])
            def collect(batch, **values):
                sample = {"sample_id": batch["sample_id"]}
                if "prediction" in values:
                    sample["pred_ln_gamma"] = values["prediction"].cpu().numpy()
                else:
                    for i in range(tensors["component_mask"].shape[1]):
                        sample[f"pred_phase1_mole_{i+1}"] = values["first"][:, i].cpu().numpy()
                        sample[f"pred_phase2_mole_{i+1}"] = values["second"][:, i].cpu().numpy()
                    sample["negative_gibbs_curvature"] = values["unstable"].cpu().numpy()
                result.append(pd.DataFrame(sample))
            loss_sums(model, batch, batch.pop("temperature"), batch.pop("embeddings"), recipe, False, observe=collect)
    pred = pd.concat(result).set_index("sample_id").loc[frame.sample_id].reset_index()
    if "ln_gamma" in frame:
        return prediction_frame(frame, pred.pred_ln_gamma.to_numpy())
    return frame[["sample_id", "system_key", "n_components", "temperature_K"]].merge(pred, on="sample_id")
