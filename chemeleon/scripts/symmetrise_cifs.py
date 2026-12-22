import json
import argparse
from pathlib import Path

from pymatgen.io.cif import CifParser, CifWriter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer


SYMPREC = 0.05
ANGLE_TOL = 5.0


def process_one_cif(cif_path: Path, output_path: Path):

    """Keep the raw CIF if parsing or symmetry refinement fails"""

    raw_cif_string = cif_path.read_text()

    try:
        parser = CifParser.from_str(raw_cif_string)
        structures = parser.parse_structures()

        if not structures:
            output_path.write_text(raw_cif_string)
            return "fallback_raw"

        struct = structures[0]

        sga = SpacegroupAnalyzer(
            struct,
            symprec=SYMPREC,
            angle_tolerance=ANGLE_TOL
        )

        refined_struct = sga.get_refined_structure()

        writer = CifWriter(
            refined_struct,
            symprec=SYMPREC,
            refine_struct=False
        )

        output_path.write_text(str(writer))
        return "symmetrised"

    except Exception:
        output_path.write_text(raw_cif_string)
        return "fallback_raw"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Directory containing raw CIF files")
    parser.add_argument("--output_dir", required=True, help="Directory to save processed CIF files")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cif_files = sorted(input_dir.glob("*.cif"))
    total = len(cif_files)
    fallback_files = []

    for i, cif_file in enumerate(cif_files, start=1):
        output_path = output_dir / cif_file.name
        status = process_one_cif(cif_file, output_path)

        if status == "fallback_raw":
            fallback_files.append(cif_file.name)

        if i % 5000 == 0:
            print(f"Processed {i}/{total} CIFs")

    fallback_count = len(fallback_files)
    symm_count = total - fallback_count
    success_rate = symm_count / total * 100 if total else 0.0

    summary = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "total_cifs": total,
        "symmetrised_count": symm_count,
        "fallback_raw_count": fallback_count,
        "symmetrisation_successful_rate": round(success_rate, 2),
    }

    summary_path = output_dir.parent / "symmetrisation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    if fallback_files:
        fallback_log_path = output_dir.parent / "fallback_raw_files.txt"
        fallback_log_path.write_text("\n".join(fallback_files))

    print(f"Symmetrised CIFs: {symm_count}")
    print(f"Fallback CIFs: {fallback_count}")
    print(f"Success rate: {success_rate:.2f}%")

    if fallback_files:
        print(f"Fallback file list saved to: {fallback_log_path}")


if __name__ == "__main__":
    main()