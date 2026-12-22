import subprocess
import sys
from pathlib import Path

# ===== Configurations =====

NUM_LOOPS = 10
STARTING_LOOP = 0
PREPARE_PREVIOUS_LOOP_DATA = True

NUM_SAMPLES = 45000
MAX_EPOCHS = 1000       # no of epoches wanna do in each training 

CHEMELEON_DIR = Path("/home/joley/Generative_models/chemeleon-dng")
CONVERT_DATA_SCRIPT = Path("/home/joley/Generative_models/converter/chemeleon_cif_csv_converter.py")
SYMMETRISE_SCRIPT = Path("/home/joley/Generative_models/symmetrise_cifs.py")
OUTPUT_DIR = Path("/home/joley/Generative_models/chemeleon_recursive_output")
MP20_DATA_DIR = CHEMELEON_DIR / "data" / "mp-20"


def run_cmd(cmd, description, cwd=None):
    print(f"\nRunning {description}")
    result = subprocess.run(cmd, shell=True, cwd=cwd)
    if result.returncode != 0:
        print(f"Error: {description} failed.")
        sys.exit(1)

def find_checkpoint(loop_num):
    loop_dir = OUTPUT_DIR / f"loop_{loop_num}"
    checkpoints = list(loop_dir.rglob("best-epoch=*.ckpt"))

    if not checkpoints:
        print(f"ERROR: Cannot find Loop {loop_num} checkpoint!")
        print(f"Check the path: {loop_dir}")
        sys.exit(1)

    best_ckpt = max(checkpoints, key=lambda x: int(x.stem.split("=")[1].split("-")[0]))
    return best_ckpt


# ============
# Main Loop
# ============

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for loop_num in range(STARTING_LOOP, NUM_LOOPS):
    print(f"LOOP {loop_num} 开始")

    loop_dir = OUTPUT_DIR / f"loop_{loop_num}"

    raw_cif_dir = loop_dir / "generated_cifs_raw"
    symm_cif_dir = loop_dir/ "generated_cifs_symm"
    csv_dir = loop_dir / "training_data"
    
    loop_dir.mkdir(parents=True, exist_ok=True)
    raw_cif_dir.mkdir(parents=True, exist_ok=True)
    symm_cif_dir.mkdir(parents=True, exist_ok=True)
   
    # ===== Step 1: Get the data ready =====
    if loop_num == 0:
        data_dir = MP20_DATA_DIR
    else:
        data_dir = OUTPUT_DIR / f"loop_{loop_num-1}" / "training_data"


    # ===== Step 2: Train the model =====

    train_cmd = (
        f"python {CHEMELEON_DIR}/scripts/train_diffusion.py with "
        f"task=dng "
        f"datamodule.data_dir={data_dir} "               # where we save the data for training, loop 0 is mp20, loop 1-9 is the converted data from previous loop
        f"trainer.max_epochs={MAX_EPOCHS} "              # how many epochs we wanna train for each loop
        f"logger.save_dir={loop_dir} "                   # where we save the checkpoints and logs for each loop
        f"optimizer.early_stopping=100 "
        f"logger.name=Symm_Chemeleon-Recursive_Loop_{loop_num} "        
    )
    run_cmd(train_cmd, f"Training Loop {loop_num}")

 
    # ===== Step 3: Find the path of the checkpoints =====

    checkpoint = find_checkpoint(loop_num)


    # ===== Step 4: Generate new structures =====
    
    generate_cmd = (
        f"chemeleon-dng dng "
        f"--num_samples={NUM_SAMPLES} "
        f"--model_path={checkpoint} "
        f"--output_dir={raw_cif_dir} "
        f"--batch_size=100 "
    )
    run_cmd(generate_cmd, f"Loop {loop_num} has generated {NUM_SAMPLES} new structures")
 
  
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

    print(f"\n Loop {loop_num} has finished!")
    print(f"Raw generated CIFs: {raw_cif_dir}")
    print(f"Symmetrised CIFs are in {symm_cif_dir}")
    print(f"Converted training data for next loop is in {csv_dir}")
    
print("\n All loops have finished!")
