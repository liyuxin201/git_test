import csv
import math
from pathlib import Path

import numpy as np

# 测试

RANDOM_SEED = 20260713
DATA_FILE = Path(__file__).with_name("wine.data")


def load_wine_data(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if row:
                rows.append([float(item) for item in row])

    data = np.array(rows, dtype=float)
    y = data[:, 0].astype(int) - 1
    x = data[:, 1:]
    return x, y


def stratified_split(y, test_ratio=0.25, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    train_idx = []
    test_idx = []

    for label in sorted(set(y.tolist())):
        idx = np.where(y == label)[0]
        rng.shuffle(idx)
        test_size = int(round(len(idx) * test_ratio))
        test_idx.extend(idx[:test_size].tolist())
        train_idx.extend(idx[test_size:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return np.array(train_idx), np.array(test_idx)


def stratified_folds(y, n_folds=5, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_folds)]

    for label in sorted(set(y.tolist())):
        idx = np.where(y == label)[0]
        rng.shuffle(idx)
        for i, sample_idx in enumerate(idx):
            folds[i % n_folds].append(sample_idx)

    return [np.array(sorted(fold)) for fold in folds]


def standardize(x_train, x_test):
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std == 0] = 1.0
    return (x_train - mean) / std, (x_test - mean) / std


def pca_transform(x_train, x_test, n_components=2):
    mean = x_train.mean(axis=0)
    centered = x_train - mean
    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    components = eigenvectors[:, :n_components]
    explained_ratio = eigenvalues[:n_components].sum() / eigenvalues.sum()
    return centered @ components, (x_test - mean) @ components, explained_ratio


def predict_centroid(x_train, y_train, x_test):
    labels = sorted(set(y_train.tolist()))
    centroids = np.vstack([x_train[y_train == label].mean(axis=0) for label in labels])
    distances = ((x_test[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(distances, axis=1)


def predict_gaussian_nb(x_train, y_train, x_test):
    labels = sorted(set(y_train.tolist()))
    scores = []

    for label in labels:
        x_class = x_train[y_train == label]
        mean = x_class.mean(axis=0)
        var = x_class.var(axis=0) + 1e-9
        prior = len(x_class) / len(x_train)
        log_likelihood = -0.5 * np.sum(np.log(2 * math.pi * var))
        log_likelihood += -0.5 * np.sum(((x_test - mean) ** 2) / var, axis=1)
        scores.append(log_likelihood + math.log(prior))

    return np.argmax(np.vstack(scores).T, axis=1)


def predict_knn(x_train, y_train, x_test, k=5):
    predictions = []

    for sample in x_test:
        distances = np.sum((x_train - sample) ** 2, axis=1)
        neighbors = np.argsort(distances)[:k]
        votes = np.bincount(y_train[neighbors], minlength=3)
        predictions.append(int(np.argmax(votes)))

    return np.array(predictions)


def confusion_matrix(y_true, y_pred, n_classes=3):
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for actual, predicted in zip(y_true, y_pred):
        matrix[int(actual), int(predicted)] += 1
    return matrix


def metrics(y_true, y_pred):
    matrix = confusion_matrix(y_true, y_pred)
    accuracy = np.trace(matrix) / matrix.sum()
    precision = []
    recall = []

    for i in range(matrix.shape[0]):
        precision.append(matrix[i, i] / matrix[:, i].sum() if matrix[:, i].sum() else 0.0)
        recall.append(matrix[i, i] / matrix[i, :].sum() if matrix[i, :].sum() else 0.0)

    return accuracy, float(np.mean(precision)), float(np.mean(recall)), matrix


def evaluate_cross_validation(x, y, model_name, use_pca=False, k=5):
    folds = stratified_folds(y)
    scores = []

    for i, test_idx in enumerate(folds):
        train_idx = np.array(sorted(set(range(len(y))) - set(test_idx.tolist())))
        x_train, x_test = standardize(x[train_idx], x[test_idx])

        if use_pca:
            x_train, x_test, _ = pca_transform(x_train, x_test, n_components=2)

        if model_name == "centroid":
            pred = predict_centroid(x_train, y[train_idx], x_test)
        elif model_name == "gnb":
            pred = predict_gaussian_nb(x_train, y[train_idx], x_test)
        elif model_name == "knn":
            pred = predict_knn(x_train, y[train_idx], x_test, k=k)
        else:
            raise ValueError(f"unknown model: {model_name}")

        accuracy, _, _, _ = metrics(y[test_idx], pred)
        scores.append(accuracy)

    return float(np.mean(scores)), float(np.std(scores, ddof=1))


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"data file not found: {DATA_FILE}")

    x, y = load_wine_data(DATA_FILE)
    train_idx, test_idx = stratified_split(y)
    x_train, x_test = standardize(x[train_idx], x[test_idx])
    pca_train, pca_test, explained_ratio = pca_transform(x_train, x_test, n_components=2)

    experiments = [
        ("最近质心", "centroid", False, 5),
        ("Gaussian Naive Bayes", "gnb", False, 5),
        ("kNN(k=3)", "knn", False, 3),
        ("kNN(k=5)", "knn", False, 5),
        ("PCA(2)+kNN(k=5)", "knn", True, 5),
    ]

    print("数据集: UCI Wine Recognition Dataset")
    print(f"样本数: {len(y)}, 特征数: {x.shape[1]}, 类别分布: {[int(np.sum(y == i)) for i in range(3)]}")
    print(f"训练集: {len(train_idx)}, 测试集: {len(test_idx)}, 随机种子: {RANDOM_SEED}")
    print(f"PCA前两个主成分方差解释率: {explained_ratio * 100:.2f}%")

    print("\n五折交叉验证:")
    for label, model_name, use_pca, k in experiments:
        mean_acc, std_acc = evaluate_cross_validation(x, y, model_name, use_pca=use_pca, k=k)
        print(f"{label}: accuracy={mean_acc * 100:.2f}%, std={std_acc * 100:.2f}%")

    holdout_models = {
        "最近质心": predict_centroid(x_train, y[train_idx], x_test),
        "Gaussian Naive Bayes": predict_gaussian_nb(x_train, y[train_idx], x_test),
        "kNN(k=5)": predict_knn(x_train, y[train_idx], x_test, k=5),
        "PCA(2)+kNN(k=5)": predict_knn(pca_train, y[train_idx], pca_test, k=5),
    }

    print("\n留出测试集:")
    for label, pred in holdout_models.items():
        accuracy, precision, recall, matrix = metrics(y[test_idx], pred)
        print(f"{label}: accuracy={accuracy * 100:.2f}%, macro_precision={precision * 100:.2f}%, macro_recall={recall * 100:.2f}%")
        if label == "kNN(k=5)":
            print("kNN(k=5)混淆矩阵:")
            print(matrix)


if __name__ == "__main__":
    main()
