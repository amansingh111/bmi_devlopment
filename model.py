import csv
from collections import Counter
from pathlib import Path

from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def train():
    unique = {}
    with Path(__file__).with_name("Bmi_male_female.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            key = (
                {"Male": 0, "Female": 1}[r["Gender"]],
                int(r["Height"]),
                int(r["Weight"]),
            )
            label = int(r["Index"])
            if unique.setdefault(key, label) != label:
                raise ValueError("Conflicting duplicate labels")
    X, T, y, v = train_test_split(
        list(unique),
        list(unique.values()),
        test_size=0.2,
        random_state=42,
        stratify=list(unique.values()),
    )
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    model.fit(X, y)
    majority = Counter(y).most_common(1)[0][0]
    return model, {
        "train": len(X),
        "test": len(T),
        "accuracy": accuracy_score(v, model.predict(T)),
        "baseline": accuracy_score(v, [majority] * len(v)),
    }


if __name__ == "__main__":
    print(train()[1])
