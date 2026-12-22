import pandas as pd
from pathlib import Path
import argparse
from pymatgen.core import Structure
from sklearn.model_selection import train_test_split

def cif_to_csv(cif_dir, output_dir, test_size=0.1, seed=42):

    cif_path = Path(cif_dir)
    cif_files = list(cif_path.glob("*.cif"))

    if len(cif_files) == 0:
        print("No CIF files found")
        return
    
    structures = []
    failed = 0 

    for i, cif_file in enumerate(cif_files):
        if i % 1000 == 0:
            print(f"Processing {i}/{len(cif_files)} CIF files")
        
        try:
            content = cif_file.read_text()
            structure = Structure.from_str(content, fmt="cif")
            structures.append({
                'material_id': cif_file.stem,
                'cif': content,
                'pretty_formula': structure.composition.reduced_formula
            })
                    
        except Exception as e:
            failed += 1
            continue

    print(f"successfully processed {len(structures)} CIF files")
    print(f"failed to process {failed} CIF files")

    df = pd.DataFrame(structures)
    df = df[['material_id', 'pretty_formula', 'cif']]

    
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        shuffle=True
    )


    val_fraction_in_trainval = test_size / (1 - test_size)

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_fraction_in_trainval,
        random_state=seed,
        shuffle=True
    )


    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    train_path = output_path / "train.csv"
    validation_path = output_path / "val.csv"
    test_path = output_path / "test.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(validation_path, index=False)
    test_df.to_csv(test_path, index=False)

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Convert CIF files to CSV format")

    parser.add_argument(
        '--input',
        required=True,
        help="Path to the directory containing CIF files"
    )

    parser.add_argument(
        '--output',
        required=True,
        help="Path to the directory where the output CSV files"     
    )

    parser.add_argument(
        "--test_size",
        type=float,
        default=0.1,
        help="Fraction for test split (default: 0.1)"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)"
    )

    args = parser.parse_args()

    out = cif_to_csv(args.input, args.output, test_size=args.test_size, seed=args.seed)
    if out is not None:
        print("Conversion from CIF to CSV is done.")

if __name__ == "__main__":
    main()