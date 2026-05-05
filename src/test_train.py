import pandas as pd

from train import preprocess_data


def test_preprocess_data_creates_binary_target():
    data = pd.DataFrame(
        {
            "school": ["GP", "MS", "GP"],
            "sex": ["F", "M", "F"],
            "age": [18, 17, 16],
            "address": ["U", "R", "U"],
            "famsize": ["GT3", "LE3", "GT3"],
            "Pstatus": ["A", "T", "T"],
            "Medu": [4, 2, 3],
            "Fedu": [4, 2, 3],
            "Mjob": ["at_home", "services", "teacher"],
            "Fjob": ["teacher", "other", "services"],
            "reason": ["course", "home", "reputation"],
            "guardian": ["mother", "father", "mother"],
            "traveltime": [2, 1, 1],
            "studytime": [2, 2, 3],
            "failures": [0, 0, 1],
            "schoolsup": ["yes", "no", "no"],
            "famsup": ["no", "yes", "yes"],
            "paid": ["no", "no", "yes"],
            "activities": ["no", "yes", "yes"],
            "nursery": ["yes", "yes", "no"],
            "higher": ["yes", "yes", "yes"],
            "internet": ["no", "yes", "yes"],
            "romantic": ["no", "no", "yes"],
            "famrel": [4, 5, 3],
            "freetime": [3, 3, 2],
            "goout": [4, 2, 3],
            "Dalc": [1, 1, 2],
            "Walc": [1, 2, 3],
            "health": [3, 4, 5],
            "absences": [6, 4, 10],
            "G1": [5, 12, 8],
            "G2": [6, 13, 9],
            "G3": [6, 14, 9],
        }
    )

    X, y = preprocess_data(data, "G3")

    assert "G3" not in X.columns
    assert "G1" not in X.columns
    assert "G2" not in X.columns
    assert len(X) == len(y)
    assert set(y.unique()).issubset({0, 1})


def test_preprocess_data_removes_duplicates():
    data = pd.DataFrame(
        {
            "school": ["GP", "GP"],
            "sex": ["F", "F"],
            "age": [18, 18],
            "address": ["U", "U"],
            "famsize": ["GT3", "GT3"],
            "Pstatus": ["A", "A"],
            "Medu": [4, 4],
            "Fedu": [4, 4],
            "Mjob": ["at_home", "at_home"],
            "Fjob": ["teacher", "teacher"],
            "reason": ["course", "course"],
            "guardian": ["mother", "mother"],
            "traveltime": [2, 2],
            "studytime": [2, 2],
            "failures": [0, 0],
            "schoolsup": ["yes", "yes"],
            "famsup": ["no", "no"],
            "paid": ["no", "no"],
            "activities": ["no", "no"],
            "nursery": ["yes", "yes"],
            "higher": ["yes", "yes"],
            "internet": ["no", "no"],
            "romantic": ["no", "no"],
            "famrel": [4, 4],
            "freetime": [3, 3],
            "goout": [4, 4],
            "Dalc": [1, 1],
            "Walc": [1, 1],
            "health": [3, 3],
            "absences": [6, 6],
            "G1": [5, 5],
            "G2": [6, 6],
            "G3": [6, 6],
        }
    )

    X, y = preprocess_data(data, "G3")

    assert len(X) == 1
    assert len(y) == 1
