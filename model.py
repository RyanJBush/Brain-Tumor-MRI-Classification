from collections import defaultdict
from time import perf_counter
import numpy as np
import torch
from torch import nn

from cohort import CONFIG

def cnn():
    return nn.Sequential(
        nn.Conv2d(1, 8, 5, stride=2, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 24, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((4,4)),
        nn.Flatten(), nn.Linear(24*4*4, 3))

def scores(y, pred):
    matrix = np.zeros((3,3),dtype=int)
    np.add.at(matrix,(y,pred),1)
    support = matrix.sum(1)
    if min(support) == 0:
        raise ValueError("All three reference classes required")
    recall = matrix.diagonal() / support
    f1 = 2 * matrix.diagonal() / (support + matrix.sum(0))
    return dict(balanced_accuracy=float(recall.mean()), macro_f1=float(f1.mean()),
                confusion=matrix.tolist(), support=support.tolist(), recall=recall.tolist())

def aggregate(rows, probabilities):
    groups = defaultdict(list)
    truth = {}
    for row, probs in zip(rows, probabilities, strict=True):
        p = row["pid"]
        if truth.setdefault(p,row["label"]) != row["label"]:
            raise ValueError("Conflicting labels in aggregation")
        groups[p].append(probs)
    out = []
    for p, values in sorted(groups.items()):
        mean = np.mean(values,axis=0,dtype=np.float64)
        if mean.shape != (3,) or not np.isfinite(mean).all() or min(mean)<0 or not np.isclose(mean.sum(),1):
            raise ValueError("Invalid probabilities")
        out.append(dict(pid=p, truth=truth[p], n_slices=len(values), cnn=int(mean.argmax()), mean=mean.tolist()))
    return out

def by_patient(rows):
    indices = defaultdict(list)
    labels = {}
    for row in rows:
        indices[row["pid"]].append(row["index"])
        labels[row["pid"]] = row["label"]
    return indices, labels

def majority(rows):
    _, labels = by_patient(rows)
    return int(np.bincount(list(labels.values()),minlength=3).argmax())

@torch.inference_mode()
def predict(net, pixels, rows):
    net.eval()
    parts = []
    batch = CONFIG["batch_size"]
    for start in range(0,len(rows),batch):
        indices = [r["index"] for r in rows[start:start+batch]]
        parts.append(net(torch.from_numpy(pixels[indices])).softmax(1).numpy())
    return aggregate(rows, np.concatenate(parts))

def train(pixels, train_rows, tune_rows, epochs, checkpoint):
    if {r["partition"] for r in train_rows} != {"train"} or {r["partition"] for r in tune_rows} != {"tune"}:
        raise ValueError("Training and selection require designated partitions")
    rng = np.random.default_rng(CONFIG["train_seed"])
    torch.manual_seed(CONFIG["train_seed"])
    net = cnn()
    optimizer = torch.optim.Adam(net.parameters(),lr=CONFIG["learning_rate"])
    groups, _ = by_patient(train_rows)
    target = {r["index"]:r["label"] for r in train_rows}
    best, history = -1, []
    for epoch in range(1,epochs+1):
        start = perf_counter()
        net.train()
        # Exactly four draws per patient, including for patients with only one slice.
        indices = np.concatenate([rng.choice(group,CONFIG["draws_per_patient"],replace=True)
                                  for group in groups.values()])
        rng.shuffle(indices)
        for offset in range(0,len(indices),CONFIG["batch_size"]):
            ix = indices[offset:offset+CONFIG["batch_size"]]
            y = torch.tensor([target[i] for i in ix])
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(net(torch.from_numpy(pixels[ix])),y)
            loss.backward()
            optimizer.step()
        pred = predict(net,pixels,tune_rows)
        score = scores([r["truth"] for r in pred],[r["cnn"] for r in pred])["balanced_accuracy"]
        history.append(dict(epoch=epoch,tune_balanced_accuracy=score,seconds=perf_counter()-start))
        if score > best:
            best, selected = score, epoch
            torch.save(net.state_dict(),checkpoint)
        if epoch == 1:
            print(f"CPU first epoch including tuning: {history[0]['seconds']:.3f} s; "
                  f"{epochs} epochs estimated {history[0]['seconds']*epochs:.2f} s.")
    return dict(history=history, selected_epoch=selected, baseline=majority(train_rows),
                parameters=sum(p.numel() for p in net.parameters()))

def report(pred, excluded):
    y = np.array([r["truth"] for r in pred])
    predictions = {k:np.array([r[k] for r in pred]) for k in ("baseline","cnn")}
    result = {k:scores(y,v) for k,v in predictions.items()}
    result.update(scored=len(y), excluded_known_patients=excluded, unscored_test_patients=0)
    recall = result["cnn"]["recall"]
    result["lower_recall_classes"] = [CONFIG["classes"][i] for i,v in enumerate(recall)
                                     if max(recall)-v >= CONFIG["material_recall_gap"]-1e-12]
    result["balanced_accuracy_ci95"] = None
    strata = [np.flatnonzero(y==i) for i in range(3)]
    if min(map(len,strata)) >= CONFIG["min_per_class_for_ci"]:
        rng = np.random.default_rng(CONFIG["bootstrap_seed"])
        draws = {k:[] for k in ("baseline","cnn","cnn_minus_baseline")}
        for _ in range(CONFIG["bootstrap_replicates"]):
            sampled = np.concatenate([rng.choice(s,len(s),replace=True) for s in strata])
            for k in predictions:
                draws[k].append(scores(y[sampled],predictions[k][sampled])["balanced_accuracy"])
            draws["cnn_minus_baseline"].append(draws["cnn"][-1]-draws["baseline"][-1])
        result["balanced_accuracy_ci95"] = {k:np.quantile(v,[.025,.975]).tolist() for k,v in draws.items()}
    return result
