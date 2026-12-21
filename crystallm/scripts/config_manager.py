import json
import os
import copy
from jsonc_parser.parser import JsoncParser
from pathlib import Path

def save_config(config_dict, config_path):
    Path(config_path).parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, 'w') as f:
        json.dump(config_dict, f, indent=4)

BASE_TRAIN_CONFIG = 'Calculations/MP20_raw/11_MP20_raw_training.jsonc'
BASE_GENERATE_CONFIG = 'Calculations/MP20_raw/21_MP20_raw_generating.jsonc'


# Training configuration function
def modify_train_config(base_train_config_path, new_train_config_path, loop_num, hf_dataset, wandb_run):
    base_config = JsoncParser.parse_file(base_train_config_path)
    config = copy.deepcopy(base_config)

    # set new output path for checkpoints
    config['output_dir'] = os.path.join(
        os.path.dirname(new_train_config_path),
        f"train_loop_{loop_num}_checkpoints"
    )
    os.makedirs(config['output_dir'], exist_ok=True)
    
    config['dataset_HF'] = hf_dataset
    config['wandb_run_name'] = wandb_run
  
    save_config(config, new_train_config_path)


# Generation configuration function
def modify_gen_config(base_generate_config_path, new_generate_config_path, loop_num, checkpoint_path, input_parquet, output_parquet, generation_temperature):
    """
    This function is to do the following work:
    1. give the path of the different checkpoints that obtained from the training step for each loop
    2. set differnt input parquet(prompts) for each loop
    3. set different output parquet for each loop
    4. set different generation temperature for each loop
    5. set the target valid cifs to 45k, since we wanna generate this num of cifs
    """
    base_config = JsoncParser.parse_file(base_generate_config_path)
    config = copy.deepcopy(base_config)

    config['model_ckpt_dir'] = checkpoint_path
    config['input_parquet'] = input_parquet
    config['output_parquet'] = output_parquet
    config['temperature'] = generation_temperature

    # Generation settings
    config['target_valid_cifs'] = 45000
    config['num_return_sequences'] = 64
    config['max_return_attempts'] = 850

    # Enable log probability scoring for perplexity analysis
    config['scoring_mode'] = 'logp'
    
    save_config(config, new_generate_config_path)


                                                                