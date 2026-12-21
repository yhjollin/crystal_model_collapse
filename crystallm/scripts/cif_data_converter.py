import sys 
import pandas as pd
import warnings
from pymatgen.core import Structure


def calculate_reduced_formula_and_check_validity(cif_string):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            structure = Structure.from_str(cif_string, fmt='cif')

            if structure.volume < 1.0 or structure.num_sites < 1:
                return None 
            return structure.composition.reduced_formula
        
        except Exception:
            return None
        
def convert_generated_to_training(df_generated_postprocessed):
    
    """
    Convert post-processed CIFs from CrystaLLM into the MP-20
    training data format.
    """
    
    df_generated_postprocessed = df_generated_postprocessed.rename(
        columns=lambda c: c.strip() if isinstance(c, str) else c
    )

    df_new_training_data = pd.DataFrame()

    df_new_training_data["Material ID"] = df_generated_postprocessed["Material ID"]
    df_new_training_data["CIF"] = df_generated_postprocessed["Generated CIF"] 
    df_new_training_data["Reduced Formula"] = df_new_training_data["CIF"].apply(calculate_reduced_formula_and_check_validity)

    df_valid = df_new_training_data.dropna(subset=["Reduced Formula"])

    df_valid = df_valid.rename(columns={
        "Material ID": "Material_ID",
        "Reduced Formula": "Reduced_Formula",
    })

    df_valid = df_valid[["Material_ID", "Reduced_Formula", "CIF"]] 


    total = len(df_generated_postprocessed)
    valid = len(df_valid)
    if total > 0:
        print(f"(Filtering Summary: Total = {total}, Valid = {valid}, ({valid/total*100:.2f}%)")
    else:
        print("No structure generated")
    return df_valid


if __name__ == "__main__":
    import argparse

    
    parser = argparse.ArgumentParser(description="Convert generated CIFs to training dataset format")
    parser.add_argument("--input_parquet", type=str, required=True,
                        help="Path to the input parquet file that has the generated CIFs.")
    parser.add_argument("--output_parquet", type=str, required=True,
                        help="Path to save the output training dataset parquet file.")
    args = parser.parse_args()

    try:
        df_input = pd.read_parquet(args.input_parquet)
        df_input = df_input.rename(columns=lambda c: c.strip() if isinstance(c, str) else c)
        if "Generated CIF" not in df_input.columns:
            print("Error: Generated CIF column not found")
            print(f"Available columns: {df_input.columns.tolist()}")
            sys.exit(1)

        if "Material ID" not in df_input.columns:
            df_input["Material ID"] = [f"gen_{i}" for i in range(len(df_input))]   

        print("Converting generated CIFs to training dataset format")
        df_output = convert_generated_to_training(df_input)
        df_output.to_parquet(args.output_parquet, index=False)
        print("done")

    except FileNotFoundError:
        print("Error: input file is not found")
        sys.exit(1)
    except Exception as e:
        print(f"Error during conversion: {e}")
        sys.exit(1)