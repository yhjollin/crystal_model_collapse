import subprocess
from pathlib import Path

import pandas as pd
from pymatgen.io.cif import CifParser, CifWriter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer


def convert_chemeleon_to_crystallm(cif_string, material_id="unknown"):
    try:
        parser = CifParser.from_str(cif_string)
        struct = parser.parse_structures()[0]

        try:
            sga = SpacegroupAnalyzer(struct)
            symm_struct = sga.get_symmetrized_structure()
            final_cif_str = str(CifWriter(symm_struct, symprec=0.1))
            print(f"{material_id} has been symmetrised. {sga.get_space_group_symbol()} ({sga.get_space_group_number()})")
        except Exception:
            final_cif_str = struct.to(fmt="cif")
            print(f"{material_id} failed to symmetrise.")
        formula = struct.composition.reduced_formula

        return {
            "Material ID": material_id,
            "Reduced Formula": formula,
            "CIF": final_cif_str,
            "error": None
        }

    except Exception as e:
        print(f"{material_id} failed to parse")
        return {
            "Material ID": material_id,
            "Reduced Formula": None,
            "CIF": None,
            "error": str(e)
        }

OUTPUT_DIR = Path("/home/joley/Generative_models/chemeleon_recursive_filtered_output")

loop_num = 1 
cif_dir = OUTPUT_DIR / f"loop_{loop_num}" / "generated_cifs_raw"
records = []

for cif_file in cif_dir.glob("*.cif"):
    content = cif_file.read_text()
    result = convert_chemeleon_to_crystallm(content, material_id=cif_file.stem)
    if result["CIF"] is not None:
        records.append({
            "Material ID": result["Material ID"],
            "Generated CIF": result["CIF"],
        })

df = pd.DataFrame(records)
df.to_parquet(OUTPUT_DIR / f"loop_{loop_num}" / "postprocess_cifs.parquet", index=False)
print(f"Loop {loop_num}: {len(records)} CIF files converted to Parquet.")

vun_cmd = (
    f"python /home/joley/Generative_models/CrystaLLM-pi/_utils/_metrics/VUN_metrics.py "
    f"--input_parquet {OUTPUT_DIR / f'loop_{loop_num}' / 'postprocess_cifs.parquet'} "
    f"--huggingface_dataset yhjollin/MP_20 "
    f"--output_parquet {OUTPUT_DIR / f'loop_{loop_num}' / 'vun_metrics.parquet'} "
    f"--num_workers 8"
)
subprocess.run(vun_cmd, shell=True)