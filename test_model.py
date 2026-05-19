import numpy as np
import pytest
from model import train_and_predict, get_accuracy

def test_predictions_not_none():
    """Test 1: Sprawdza, czy otrzymujemy jakąkolwiek predykcję."""
    preds, _ = train_and_predict()
    assert preds is not None, "Predictions should not be None."

def test_predictions_length():
    """Test 2 (na 5): Sprawdza, czy długość listy predykcji jest > 0 i czy odpowiada liczbie próbek."""
    preds, y_test = train_and_predict()
    assert len(preds) > 0, "Długość predykcji powinna być większa od 0"
    assert len(preds) == len(y_test), f"Oczekiwano {len(y_test)} predykcji, otrzymano {len(preds)}"

def test_predictions_value_range():
    """Test 3 (na 5): Sprawdza, czy wartości mieszczą się w zakresie (Dla Iris: 0, 1, 2)."""
    preds, _ = train_and_predict()
    valid_classes = {0, 1, 2}
    unique_preds = set(preds)
    assert unique_preds.issubset(valid_classes), f"Znaleziono nieprawidłowe klasy: {unique_preds - valid_classes}"

def test_model_accuracy():
    """Test 4 (na 5): Sprawdza, czy model osiąga co najmniej 70% dokładności."""
    preds, y_test = train_and_predict()
    accuracy = get_accuracy(preds, y_test)
    assert accuracy >= 0.70, f"Dokładność modelu jest za niska: {accuracy*100:.2f}%"
