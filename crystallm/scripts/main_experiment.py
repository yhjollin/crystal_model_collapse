import os
import sys
import json
import subprocess
import pandas as pd
from datasets import load_dataset
from config_manager import modify_train_config, modify_gen_config, BASE_TRAIN_CONFIG, BASE_GENERATE_CONFIG

# A. Define constant and loop parameters

# Experiment settings

TEST_MODE = True
EXPERIMENT_TYPE = "recursive" 
# How many loops i want to do?
NUM_LOOPS = 1 if TEST_MODE else 10
INITIAL_HF_DATASET = "yhjollin/MP_20"

if TEST_MODE:
    BASE_TRAIN_CONFIG = '/home/joley/Generative_models/Loop/test_training.jsonc'
    BASE_GENERATE_CONFIG = '/home/joley/Generative_models/Loop/test_generating.jsonc'
    OUTPUT_DIR = "/home/joley/Generative_models/Benchmark/CrystaLLM/recursive_seed_42"
    print(">>> TEST MODE IS ON: Using test training config and output dir.")
else:
    BASE_TRAIN_CONFIG = 'Calculations/MP20_raw/11_MP20_raw_training.jsonc'
    BASE_GENERATE_CONFIG = '/home/joley/Generative_models/Loop/test_generating.jsonc'
    OUTPUT_DIR = "/home/joley/Generative_models/Loop/Self_Training_Loop_Outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# B. Scripts

TRAINING_model_script = "/home/joley/Generative_models/CrystaLLM-pi/_train.py"
PROMPTS_create_script = "/home/joley/Generative_models/CrystaLLM-pi/_utils/_generating/make_prompts.py"
GENERATE_cifs_script = "/home/joley/Generative_models/CrystaLLM-pi/_utils/_generating/generate_CIFs.py"
POSTPROCESS_script = "/home/joley/Generative_models/CrystaLLM-pi/_utils/_generating/postprocess.py"
CLEANING_NORMALIZE_data_script = "/home/joley/Generative_models/CrystaLLM-pi/_utils/_preprocessing/_cleaning.py"
HF_upload_script = "/home/joley/Generative_models/CrystaLLM-pi/_utils/_preprocessing/_save_dataset_to_HF.py"
CIFs_to_DATA_script = "/home/joley/Generative_models/Loop/cif_data_converter.py"


def run_python_script(above_script_path, args_list):
    command_list = ["python", above_script_path] + args_list

    result = subprocess.run(command_list)
    if result.returncode != 0:
        print(f"Error: Script {above_script_path} failed")
        sys.exit(1)


# C. Initialise the loop state
current_hf_dataset = INITIAL_HF_DATASET
current_temperature = 1.0

if EXPERIMENT_TYPE == 'cumulative':
    ORIGINAL_DATASET = INITIAL_HF_DATASET
    CUMULATIVE_DATA_DIR = os.path.join(OUTPUT_DIR, "cumulative_datasets")
    os.makedirs(CUMULATIVE_DATA_DIR, exist_ok=True)

# D. Main Loop
for loop_num in range(NUM_LOOPS):

    print(f"Start looping in the number of {loop_num}")
    
    loop_dir = os.path.join(OUTPUT_DIR, f"Loop_{loop_num}")
    os.makedirs(loop_dir, exist_ok=True)

    # 1. Training Step
    print(f"Step 1: Training Step")
    train_config_path = os.path.join(loop_dir, f"1_train_config_loop_{loop_num}.jsonc")
    wandb_run_name = f"Recursive_seed42_Loop_{loop_num}"

    modify_train_config(
        base_train_config_path=BASE_TRAIN_CONFIG,
        new_train_config_path=train_config_path,
        loop_num=loop_num,
        hf_dataset=current_hf_dataset,
        wandb_run=wandb_run_name
    )
    run_python_script(TRAINING_model_script, ["--config", train_config_path])
    print(f"Training step completed for loop {loop_num}.")

    # ===========================================================================

    # 2. Creating Prompts Step
    print(f"\n Step 2: Creating Prompts Step")
    prompts_output = os.path.join(loop_dir, f"2_prompts_loop_{loop_num}.parquet")

    run_python_script(
        PROMPTS_create_script,
        [
            "--manual",
            "--level", "level_1",
            "--output_parquet", prompts_output
        ]
    )

    print(f"\n Prompts completed for loop {loop_num}. \nPrompts saved to {prompts_output}.")

    # ===========================================================================

    # 3. Generation Step
    print(f"\n>>> Step 3: Generation Step")

    checkpoint_dir = os.path.join(loop_dir, f"train_loop_{loop_num}_checkpoints")
    
    checkpoints = []
    
    all_files = os.listdir(checkpoint_dir)
    for file in all_files:
        if file.startswith("checkpoint-"):
            checkpoints.append(file)
    if not checkpoints:
        print(f"Error: No checkpoints has found in {checkpoint_dir}")
        sys.exit(1)

    latest_checkpoint = sorted(checkpoints, key = lambda x: int(x.split("-")[1]))[-1]
    latest_checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)

    generated_cifs_output = os.path.join(loop_dir, f"4_generated_cifs_loop_{loop_num}.parquet")
    gen_config_path = os.path.join(loop_dir, f"3_gen_config_loop_{loop_num}.jsonc")

    modify_gen_config(
        base_generate_config_path=BASE_GENERATE_CONFIG,
        new_generate_config_path=gen_config_path,
        loop_num=loop_num,
        checkpoint_path=latest_checkpoint_path,
        input_parquet=prompts_output,
        output_parquet=generated_cifs_output,
        generation_temperature=current_temperature
    )
    run_python_script(GENERATE_cifs_script, ["--config", gen_config_path])

    print(f"\n CIFs has been generated successfully for loop {loop_num}.")

    # ===========================================================================
    
    # 4. Post-processing Step
    print(f"\n Step 4: Post-processing Step")

    postprocessed_cifs = os.path.join(loop_dir, f"5_postprocessed_cifs_loop_{loop_num}.parquet")

    run_python_script(
        POSTPROCESS_script,
        [
            "--input_parquet", generated_cifs_output,
            "--output_parquet", postprocessed_cifs,
            "--num_workers", "4"
        ]
    )

    # Analyse how many generation attempts it takes to get the final 45k one
    try:
        stats_json_path = generated_cifs_output.replace('.parquet', '_generation_attempts.json')
        
        if os.path.exists(stats_json_path):
            with open(stats_json_path, 'r') as f:
                generation_stats = json.load(f)
            
            df_postprocessed = pd.read_parquet(postprocessed_cifs)
            final_valid = len(df_postprocessed)

            total_attempts = generation_stats["total_attempts"]
            total_nan_failures = generation_stats["nan_failures"]
            total_validation_failures = generation_stats["validation_failures"]
            total_exceptions = generation_stats["exceptions"]
            successful_from_generation = generation_stats["successful_cifs"]

            postprocess_filtered = successful_from_generation - final_valid

            with open(gen_config_path, 'r') as f:
                gen_config = json.load(f)
            
            num_return_sequences = gen_config.get('num_return_sequences', 64)
            max_return_attempts = gen_config.get('max_return_attempts', 750)

            total_sequences_attempted = total_attempts * num_return_sequences
            total_failures = total_nan_failures + total_validation_failures + postprocess_filtered + total_exceptions
            overall_success_rate = (final_valid / total_sequences_attempted) * 100 if total_sequences_attempted > 0 else 0 

            loop_stats = {
                "loop_num": loop_num,
                "experiment_type": EXPERIMENT_TYPE,
                "configuration": {
                    'num_return_sequences': num_return_sequences,
                    'max_return_attempts': max_return_attempts,
                    'temperature': float(current_temperature)
                },
                "generation_process": {
                    "generation_rounds": total_attempts,
                    "total_sequences_attempted": total_sequences_attempted
                },
                "failures": {
                    "nan_failures": total_nan_failures,
                    "validation_failures": total_validation_failures,
                    "exceptions": total_exceptions,
                    "postprocess_losses": postprocess_filtered,
                    "total_failures": total_failures
                },
                "success": {
                    'from_generation': successful_from_generation,
                    'final_valid': final_valid,
                    'overall_success_rate_percent': overall_success_rate
                }
            }

            loop_stats_file = os.path.join(loop_dir, f"8_generation_attempts_analysis_loop_{loop_num}.json")
            with open(loop_stats_file, 'w') as f:
                json.dump(loop_stats, f, indent=2)

            # update the summary csv across all loops
            generation_attempts_csv = os.path.join(OUTPUT_DIR, "all_loop_generation_attempts.csv")

            csv_row = {
                "loop_num": loop_num,
                "experiment_type": EXPERIMENT_TYPE,
                "num_return_sequences": num_return_sequences,
                "max_return_attempts": max_return_attempts,
                "temperature": float(current_temperature),
                "generation_rounds": total_attempts,
                "total_sequences_attempted": total_sequences_attempted,
                "nan_failures": total_nan_failures,
                "validation_failures": total_validation_failures,
                "exceptions": total_exceptions,
                "postprocess_losses": postprocess_filtered,
                "total_failures": total_failures,
                "successful_from_generation": successful_from_generation,
                "final_valid": final_valid,
                "overall_success_rate_percent": overall_success_rate
            }

            df_csv = pd.DataFrame([csv_row])
            
            if os.path.exists(generation_attempts_csv):
                df_existing = pd.read_csv(generation_attempts_csv)
                df_csv = pd.concat([df_existing, df_csv], ignore_index=True)

            df_csv.to_csv(generation_attempts_csv, index=False)

        else:
            print(f"Generation statistics JSON file not found at: {stats_json_path}")

    except Exception as e:
        print(f"Error analysing how many failed attempts it takes to get to 45k")

    # ===========================================================================

    # 5. Converting generated CIFs to New Training dataset
    print(f"\n Step 5: Converting generated CIFs to New Training dataset")

    training_data_output = os.path.join(loop_dir, f"6_training_data_loop_{loop_num}.parquet")

    run_python_script(
        CIFs_to_DATA_script,
        [
            "--input_parquet", postprocessed_cifs,
            "--output_parquet", training_data_output
        ]
    )

    print(f"\n New training dataset has been created successfully for loop {loop_num}.\nData saved to {training_data_output}.")


    # ===========================================================================
    
    # 6. Clean and Normalise the training data 
    print(f"\n Step 6: Cleaning and normalise the data for the next round")


    cleaned_data_output = os.path.join(loop_dir, f"7_clean_data_loop_{loop_num}.parquet")

    run_python_script(
        CLEANING_NORMALIZE_data_script,
        [
            "--input_parquet", training_data_output,
            "--output_parquet", cleaned_data_output,
            "--num_workers", "8",
            "--property_columns", "[]"
        ]
    )

    print(f"\n Cleaning completed for loop {loop_num}.")

    # ===========================================================================
    # ===========================================================================
    # If the experiment type is cumulative, the dataset will be merged with the original dataset
    if EXPERIMENT_TYPE == 'cumulative':
        print(f"\n Step 6.5 Merging datasets for cumulative experiment")
        merge_data_output = os.path.join(loop_dir, f"7b_merged_data_loop_{loop_num}.parquet")

        try:
            training_dataset = load_dataset(current_hf_dataset)

            df_training = pd.concat([
                pd.DataFrame(training_dataset[split])
                for split in training_dataset.keys()
            ], ignore_index=True)

            print(f"Current training dataset : {len(df_training):,} structures")

        except Exception as e:
            print(f"Error: Could not load training dataset")
            sys.exit(1)

        # Load the newly produced dataset that obtained from newly generated CIFs
        df_new = pd.read_parquet(cleaned_data_output)
        # Merge two datasets 
        df_merged = pd.concat([df_training, df_new], ignore_index=True)
        # Save the merged dataset
        df_merged.to_parquet(merge_data_output, index=False)
        data_to_upload = merge_data_output

    else:
        data_to_upload = cleaned_data_output
        print(f"\n>>> Experiment type is not cumulative, skipping dataset merging step.\nRecursive Mode: Using only current loop data")
    
    # ===========================================================================
    
    # 7. Upload to Hugging face
    print(f"\n Step 7: Upload the cleaned data to Hugging face for training")

    next_loop_num = loop_num + 1
    new_dataset_name = f"Loop_{next_loop_num}"

    run_python_script(
        HF_upload_script,
        [
            "--input_parquet", data_to_upload,
            "--output_parquet", new_dataset_name,
            "--test_size", "0.1",
            "--valid_size", "0.1",
            "--HF_username", "yhjollin",
            "--save_local",
            "--save_hub"
        ]
    )

    current_hf_dataset = f"yhjollin/{new_dataset_name}"
    print(f"\n>>> Next loop will use dataset: {current_hf_dataset}")

    # ===========================================================================

print(f"ALL LOOPS COMPLETED!")
print(f"Total loops executed: {NUM_LOOPS}")
print(f"Final dataset: {current_hf_dataset}")
print(f"All outputs saved to: {OUTPUT_DIR}")