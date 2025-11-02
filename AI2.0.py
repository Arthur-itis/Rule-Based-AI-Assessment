# parts of code developed with the help of AI language model
# Crisp model accuracy - ~56%
# Fuzzy v1 accuracy - ~48%
# Fuzzy v2 accuracy - ~50%
import csv
import matplotlib.pyplot as plt
import numpy as np
import os
from collections import Counter
from typing import List, Tuple

# === DATA LOADING ===
def load_train() -> List[Tuple[int, int, str, str]]:
    """Load training data with Age, Credit amount, Purpose, Risk."""
    with open("training_data.csv") as f:
        r = csv.DictReader(f)
        return [(int(row['Age']), int(row['Credit amount']), row['Purpose'].lower(), row['Risk'].lower()) for row in r]

def load_test() -> List[Tuple[int, int, str]]:
    """Load test data with Age, Credit amount, Purpose (no Risk)."""
    with open("test_data.csv") as f:
        r = csv.DictReader(f)
        return [(int(row['Age']), int(row['Credit amount']), row['Purpose'].lower()) for row in r]

# === DATA ANALYSIS (for threshold justification) ===
def analyse_data():
    """Print data stats to justify fuzzy thresholds."""
    train = load_train()
    ages = [r[0] for r in train]
    credits = [r[1] for r in train]
    print(f"Age:  min={min(ages)}, max={max(ages)}, mean={sum(ages)/len(ages):.1f}")
    print(f"Credit: min={min(credits)}, max={max(credits)}, mean={sum(credits)/len(credits):.1f}")
    # Thresholds: low < 2500, high > 7000 
    print("Fuzzy thresholds: low_credit < £2500, high_credit > £7000 (data-driven)")

# === MODELS ===
def crisp(age: int, credit: int, purpose: str = None) -> str:
    """Traditional rule-based model (baseline)."""

    if age < 30 and credit < 2000: return 'good'
    elif age < 30 and credit >= 2000: return 'bad'
    elif age >= 30 and credit < 2000: return 'good'
    elif age >= 30 and credit >= 5000: return 'bad'
    else: return 'good'

def fuzzy_v1(age: int, credit: int, purpose: str = None) -> str:
    """Initial fuzzy model – Age + Credit only."""
    young = max(0, min(1, (35 - age) / 5)) if age < 35 else 0
    middle = max(0, min(1, (50 - abs(age - 40)) / 10)) if 30 <= age <= 50 else 0
    low_c = max(0, min(1, (2000 - credit) / 2000)) if credit <= 2000 else 0
    high_c = max(0, min(1, (credit - 5000) / 1000)) if credit > 5000 else 0

    # rules with confidence weights
    r1 = young * high_c * 0.8   # young + high → bad
    r2 = middle * 0.6           # middle-aged → good
    r3 = low_c * 0.7            # low credit → good

    score = max(r1, r2, r3)
    return 'bad' if score > 0.5 else 'good'

def fuzzy_v2(age: int, credit: int, purpose: str) -> str:
    """Refined fuzzy model – Age + Credit + Purpose."""
    young = max(0, min(1, (30 - age) / 11)) if age < 30 else 0
    low_c = max(0, min(1, (2500 - credit) / 2500)) if credit <= 2500 else 0
    high_c = max(0, min(1, (credit - 7000) / 5000)) if credit > 7000 else 0
    car = 1 if 'car' in purpose else 0

    r1 = young * high_c * 0.9    # young + high → bad
    r2 = car * high_c * 0.85     # car loan + high → bad
    r3 = low_c * 0.8             # low credit → good

    score = max(r1, r2, r3)
    return 'bad' if score > 0.55 else 'good'

# === EVALUATION ===
def accuracy(model, data, use_purpose: bool) -> float:
    """Calculate accuracy on training data."""
    correct = sum(1 for row in data if model(*row[:3] if use_purpose else row[:2]) == row[3])
    return correct / len(data)

# === TEST PREDICTIONS ===
def predict_on_test(model, data, use_purpose: bool) -> List[str]:
    """Generate predictions for test data."""
    return [model(*row[:3] if use_purpose else row[:2]) for row in data]

# === MAIN ===
if __name__ == "__main__":
    train = load_train()
    test = load_test()

    # 1. Data analysis (justification for thresholds)
    analyse_data()

    # 2. Class balance
    risks = Counter(r[3] for r in train)
    print(f"\nClass balance: good={risks['good']}, bad={risks['bad']} ({len(train)} total)")

    # 3. Model accuracies
    print(f"\nCrisp Baseline Accuracy: {accuracy(crisp, train, False):.2%}")
    print(f"Fuzzy v1 Accuracy: {accuracy(fuzzy_v1, train, False):.2%}")
    print(f"Fuzzy v2 Accuracy: {accuracy(fuzzy_v2, train, True):.2%}")

    # 4. Test predictions (first 10)
    print("\n--- TEST PREDICTIONS (First 10) ---")
    crisp_preds = predict_on_test(crisp, test, False)
    fuzzy_v2_preds = predict_on_test(fuzzy_v2, test, True)

    print("Entry | Age | Credit | Purpose | Crisp | Fuzzy v2")
    print("-" * 50)
    for i, (age, credit, purpose) in enumerate(test[:10]):
        print(f"{i+1:5} | {age:3} | £{credit:5} | {purpose:15} | {crisp_preds[i]:5} | {fuzzy_v2_preds[i]:5}")

# chart of data using matplotlib

def create_chart():
    models = ['Crisp', 'Fuzzy v1', 'Fuzzy v2']
    accuracies = [56.00, 50.18, 51.34]
    literature_avg = 79.0
    majority_baseline = 70.0

    # Ensure output directory
    output_path = 'accuracy_chart_fancy.png'
    
    plt.style.use('default') 
    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(models, accuracies, color=['#1f77b4', '#ff7f0e', '#2ca02c'],
                  edgecolor='black', linewidth=1.2, alpha=0.9)

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height}%', ha='center', va='bottom', fontweight='bold', fontsize=11)

    ax.axhline(y=majority_baseline, color='gray', linestyle=':', linewidth=2)
    ax.text(0.02, majority_baseline + 1, f'{majority_baseline}% Majority-Class', 
            color='gray', va='bottom', ha='left', fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title('Rule-Based Credit Risk Models: Performance vs. Literature Benchmark', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig) 

    print(f"Chart successfully saved: {os.path.abspath(output_path)}")

if __name__ == "__main__":

    print("\nGenerating chart...")
    create_chart()  # this will now WORK