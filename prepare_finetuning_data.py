import json
import os
import random
import glob

# --- File Paths ---
# Change this:
# DEV_FILE = os.path.join("data", "dev.missci.jsonl")

# To this:
TRAIN_FILE = os.path.join("data", "missci.jsonl") # Use your master file or dedicated train split
SYNTHETIC_FILE = os.path.join("data", "synthetic_dataset_eval.jsonl")
OUTPUT_FILE = os.path.join("data", "train_formatted.jsonl")

# --- Instruction Variations ---
INSTRUCTIONS = [
    "You are the Chief Editor of a top-tier Medical Journal. Identify the logical fallacy in the claim and return ONLY valid JSON.",
    "Act as an expert fact-checker. Detect the logical fallacy and respond strictly in JSON format.",
    "Analyze the claim carefully and identify the logical fallacy. Return structured JSON only.",
]

def format_output(fallacy, explanation):
    """Creates structured JSON output with reasoning."""
    
    confidence = random.randint(85, 98)

    # Add reasoning structure
    formatted_explanation = (
        "Step-by-step reasoning:\n"
        f"{explanation}\n"
        f"Final conclusion: {fallacy}"
    )

    output_dict = {
        "verdict": "FALSE" if fallacy != "None" else "TRUE",
        "fallacy_name": fallacy,
        "confidence": confidence,
        "explanation": formatted_explanation
    }

    return json.dumps(output_dict, ensure_ascii=False)


def process_dev_data(training_data):
    """Process original MISSCI dev dataset (nested structure)."""
    
    if not os.path.exists(DEV_FILE):
        print(f"❌ Could not find {DEV_FILE}")
        return
    
    print(f"📂 Reading dev data from {DEV_FILE}...")

    with open(DEV_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                entry = json.loads(line.strip())
                claim = entry['argument']['claim']

                fallacy = "Unknown"
                explanation = "No explanation provided."

                if 'fallacies' in entry['argument'] and entry['argument']['fallacies']:
                    f_context = entry['argument']['fallacies'][0]
                    explanation = f_context.get('consolidation_comment', explanation)

                    if 'interchangeable_fallacies' in f_context and f_context['interchangeable_fallacies']:
                        fallacy = f_context['interchangeable_fallacies'][0].get('class', fallacy)

                if fallacy != "Unknown":
                    training_data.append({
                        "instruction": random.choice(INSTRUCTIONS),
                        "input": f"CASE CLAIM: \"{claim}\"\nEvaluate the reasoning carefully.",
                        "output": format_output(fallacy, explanation)
                    })

            except Exception as e:
                print(f"⚠️ Error parsing dev entry: {e}")


def process_synthetic_data(training_data):
    """Process synthetic dataset (flat structure)."""
    
    if not os.path.exists(SYNTHETIC_FILE):
        print(f"❌ Could not find {SYNTHETIC_FILE}")
        return
    
    print(f"📂 Reading synthetic data from {SYNTHETIC_FILE}...")

    with open(SYNTHETIC_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                entry = json.loads(line.strip())

                claim = entry.get('claim', '')
                fallacy = entry.get('fallacy_type', 'Unknown')
                explanation = entry.get('explanation', 'Synthetic reasoning.')

                if claim and fallacy != "Unknown":
                    training_data.append({
                        "instruction": random.choice(INSTRUCTIONS),
                        "input": f"CASE CLAIM: \"{claim}\"\nEvaluate the reasoning carefully.",
                        "output": format_output(fallacy, explanation)
                    })

            except Exception as e:
                print(f"⚠️ Error parsing synthetic entry: {e}")


def add_optional_true_cases(training_data, ratio=0.05):
    """
    Add small percentage of TRUE (no fallacy) cases.
    Prevents model from always predicting FALSE.
    """

    num_samples = int(len(training_data) * ratio)

    for _ in range(num_samples):
        training_data.append({
            "instruction": random.choice(INSTRUCTIONS),
            "input": "CASE CLAIM: \"Regular exercise improves overall health.\"",
            "output": json.dumps({
                "verdict": "TRUE",
                "fallacy_name": "None",
                "confidence": random.randint(85, 95),
                "explanation": "Step-by-step reasoning:\nThe claim is supported by scientific evidence.\nFinal conclusion: No fallacy."
            })
        })


def save_output(training_data):
    """Save formatted dataset."""
    
    if not training_data:
        print("❌ No data to save.")
        return

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for item in training_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\n✅ SUCCESS: Saved {len(training_data)} samples to {OUTPUT_FILE}")


def process_data():
    print("🚀 Starting Data Formatting for Fine-Tuning...\n")

    training_data = []

    # Process both datasets
    process_dev_data(training_data)
    process_synthetic_data(training_data)

    # Optional: Add TRUE samples
    add_optional_true_cases(training_data, ratio=0.05)

    # Shuffle for better training
    random.shuffle(training_data)

    # Save output
    save_output(training_data)


if __name__ == "__main__":
    process_data()