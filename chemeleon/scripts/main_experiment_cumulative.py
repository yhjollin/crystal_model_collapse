
import sys
import subprocess
import json
import pandas as pd
from pathlib import Path

# ===== Configurations =====

NUM_LOOPS = 10
NUM_SAMPLES = 45000
MAX_EPOCHS = 1000       # no of epoches wanna do in each training

CHEMELEON_DIR = Path("/home/joley/Generative_models/chemeleon-dng")
CONVERT_DATA_SCRIPT = Path("/home/joley/Generative_models/converter/chemeleon_cif_csv_converter.py")
SYMMETRISE_SCRIPT = Path("/home/joley/Generative_models/symmetrise_cifs.py")
OUTPUT_DIR = Path("/home/joley/Generative_models/chemeleon_cumulative_output")
MP20_DATA_DIR = CHEMELEON_DIR / "data" / "mp-20"
COMMON_LOOP0_DIR = Path("/home/joley/Generative_models/chemeleon_recursive_output/loop_0")
COMMON_LOOP0_TRAINING_DATA = COMMON_LOOP0_DIR / "training_data"
SUMMARY_CSV = OUTPUT_DIR / "cumulative_loop_summary.csv"
SUMMARY_JSON = OUTPUT_DIR / "cumulative_loop_summary.json"

def run_cmd(cmd, description, cwd=None):
    print(f"\nRunning {description}")
    result = subprocess.run(cmd, shell=True, cwd=cwd)
    if result.returncode != 0:
        print(f"Error: {description} failed.")
        sys.exit(1) 

# ===== Prepare Dataset =====

COMMON_COLS = ["material_id", "pretty_formula", "cif"]

def get_previous_training_data(prev_loop):
    # Both experiments share the same Loop 0 data
    if prev_loop == 0:
        return COMMON_LOOP0_TRAINING_DATA
    return OUTPUT_DIR / f"loop_{prev_loop}" / "training_data"


def combine_data(loop_num, combined_dir):
    combined_loop_dir = combined_dir / f"combined_loop_{loop_num}"
    combined_loop_dir.mkdir(parents=True, exist_ok=True)

    combined_counts = {}

    # Combine MP20 and all previous generations for each split
    for split in ["train", "val", "test"]:
        mp20_csv = MP20_DATA_DIR / f"{split}.csv"
        dfs = [pd.read_csv(mp20_csv)[COMMON_COLS]]

        for prev_loop in range(loop_num):
            data_dir = get_previous_training_data(prev_loop)
            generated_csv = data_dir / f"{split}.csv"
            dfs.append(pd.read_csv(generated_csv)[COMMON_COLS])

        combined_df = pd.concat(dfs, ignore_index=True)
        combined_df.to_csv(combined_loop_dir / f"{split}.csv", index=False)

        combined_counts[f"combined_{split}_rows"] = len(combined_df)
        print(f"Loop {loop_num}: {split} = {len(combined_df):,} structures")

    combined_counts["combined_total_rows"] = sum(combined_counts.values())

    return combined_loop_dir, combined_counts

# ====== Count how many cif files have been generated in each loop ======
# This is to check if the generation step is working or not, and how many cif files

def count_generated_cifs(cif_dir):
    if not cif_dir.exists():
        return 0
    
    cif_files = list(cif_dir.rglob("*.cif")) + list(cif_dir.rglob("*.CIF"))
    return len(cif_files)


# ===== Checkpoint =====

def find_checkpoint(loop_num):
    loop_dir = OUTPUT_DIR / f"loop_{loop_num}"
    checkpoints = list(loop_dir.rglob("best-epoch=*.ckpt"))
    
    if not checkpoints:
        print(f"Cannot find Loop {loop_num} checkpoint! Stop the loop.")
        print(f"Check the path: {loop_dir}")
        sys.exit(1)
    
    best_ckpt = max(checkpoints, key=lambda x: int(x.stem.split("=")[1].split("-")[0]))
    return best_ckpt


# ===== Check converted training data =====

# Check converted training data

def check_converted_training_data(csv_dir, expected_total=None):
    converted_counts = {}

    for split in ["train", "val", "test"]:
        csv_file = csv_dir / f"{split}.csv"
        df = pd.read_csv(csv_file, usecols=COMMON_COLS)

        converted_counts[f"converted_{split}_rows"] = len(df)
        print(f"{split}: {len(df):,} structures")

    total_rows = sum(converted_counts.values())
    converted_counts["converted_total_rows"] = total_rows

    if expected_total:
        converted_counts["converted_ratio"] = total_rows / expected_total

        if total_rows < expected_total * 0.95:
            print(f"Warning: Only {total_rows:,} of {expected_total:,} "
                  "expected structures were converted.")
    else:
        converted_counts["converted_ratio"] = None

    return converted_counts

# ===== Save summary data =====

def save_loop_summary(summary):
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame([summary])

    if SUMMARY_CSV.exists():
        previous = pd.read_csv(SUMMARY_CSV)
        df = pd.concat([previous, df], ignore_index=True)

    df = df.drop_duplicates(subset="loop", keep="last").sort_values("loop")

    df.to_csv(SUMMARY_CSV, index=False)

    with open(SUMMARY_JSON, "w") as f:
        json.dump(df.to_dict(orient="records"), f, indent=2)

# ===========
# Main Loop
# ============

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
combined_dir = OUTPUT_DIR / "combined_data"   # ← 专门存合并数据的文件夹
combined_dir.mkdir(parents=True, exist_ok=True)

for loop_num in range(1, NUM_LOOPS):
    print(f"LOOP {loop_num} starting...")

    loop_dir = OUTPUT_DIR / f"loop_{loop_num}"

    raw_cif_dir = loop_dir / "generated_cifs_raw"
    symm_cif_dir = loop_dir/ "generated_cifs_symm"
    csv_dir = loop_dir / "training_data"
    
    loop_dir.mkdir(parents=True, exist_ok=True)
    raw_cif_dir.mkdir(parents=True, exist_ok=True)
    symm_cif_dir.mkdir(parents=True, exist_ok=True)

    # ===== Step 1: Get the data ready =====

    data_dir, combined_counts = combine_data(loop_num, combined_dir)

  
    # ===== Step 2: Train the model =====

    train_cmd = (
        f"python {CHEMELEON_DIR}/scripts/train_diffusion.py with "
        f"task=dng "
        f"datamodule.data_dir={data_dir} "               # where we save the data for training, loop 0 is mp20, loop 1-9 is the converted data from previous loop
        f"trainer.max_epochs={MAX_EPOCHS} "              # how many epoches we wanna train for each loop
        f"logger.save_dir={loop_dir} "                   # where we save the checkpoints and logs for each loop
        f"optimizer.early_stopping=100 "
        f"logger.name=Chemeleon-Cumulative-Loop_{loop_num} "        
    )
    run_cmd(train_cmd, f"Training Loop {loop_num}", cwd=CHEMELEON_DIR)

    
    # ===== Step 3: Finf the path of the checkpoints =====

    checkpoint = find_checkpoint(loop_num)


    # ===== Step 4: Generate new structures =====

    generate_cmd = (
        f"chemeleon-dng dng "
        f"--num_samples={NUM_SAMPLES} "
        f"--model_path={checkpoint} "
        f"--output_dir={raw_cif_dir} "
        f"--batch_size=100 "
    )
    run_cmd(generate_cmd, f"Loop {loop_num} has generated {NUM_SAMPLES} new structures", cwd=CHEMELEON_DIR)


    # ===== Step 5: Symmetrise generated cifs before conversion for next loop=====

    symm_cmd = (
        f"python {SYMMETRISE_SCRIPT} "
        f"--input_dir {raw_cif_dir} "
        f"--output_dir {symm_cif_dir} "
    )
    run_cmd(symm_cmd, f"Symmetrising generated CIFs for Loop {loop_num}")
    

    # ===== Step 6: Convert cifs to csv for next loop =====

    convert_cmd = (
        f"python {CONVERT_DATA_SCRIPT} "
        f"--input {symm_cif_dir} "
        f"--output {csv_dir} "
    )
    run_cmd(convert_cmd, f"Loop {loop_num} has converted cifs to csv training data for next loop")
    
  
    # ======= Step 7. Summary of this loop ======

    raw_cifs_count = count_generated_cifs(raw_cif_dir)
    symm_cifs_count = count_generated_cifs(symm_cif_dir)
    converted_counts = check_converted_training_data(csv_dir, expected_total=NUM_SAMPLES)

    loop_summary = {
        "loop": loop_num,
        "expected_generated": NUM_SAMPLES,
        "raw_cifs_count": raw_cifs_count,
        "symm_cifs_count": symm_cifs_count,
        **converted_counts,
        **combined_counts,
    }

    save_loop_summary(loop_summary)

    print(f"Loop {loop_num} completed.")
    print(f"Raw CIFs: {raw_cifs_count}")
    print(f"Symmetrised CIFs: {symm_cifs_count}")
    print(f"Converted structures: {converted_counts['converted_total_rows']}")

print("\nAll loops completed.")