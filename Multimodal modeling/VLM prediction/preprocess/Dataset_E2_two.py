import pandas as pd
import os

def prepare_pmcclip_tab2text(
    excel_path,
    image_dir,
    output_csv
):
    df_mass_desc = pd.read_excel(excel_path, sheet_name="mass_description")
    df_mass_enh  = pd.read_excel(excel_path, sheet_name="mass enhancement_description")

    if "Mass density" not in df_mass_desc.columns:
        df_mass_desc["Mass density"] = ""
    if "Mass enhancement pattern" not in df_mass_desc.columns:
        df_mass_desc["Mass enhancement pattern"] = ""

    if "Mass density" not in df_mass_enh.columns:
        df_mass_enh["Mass density"] = ""
    if "Mass enhancement pattern" not in df_mass_enh.columns:
        df_mass_enh["Mass enhancement pattern"] = ""

    df_mass_desc["Mass enhancement pattern"] = ""

    df_mass_enh["Mass density"] = ""

    df = pd.concat([df_mass_desc, df_mass_enh], ignore_index=True)

    side_map = {"L": "left breast", "R": "right breast"}
    df["Side_full"] = df["Side"].map(side_map).fillna(df["Side"])

    type_map = {"DM": "Digital Mammography", "CESM": "Contrast-Enhanced Spectral Mammography"}
    df["Type_full"] = df["Type"].map(type_map).fillna(df["Type"])

    density_map = {
        "A": "(A) Almost entirely fatty (The breast is almost entirely composed of fat; low density).",
        "B": "(B) Scattered areas of fibroglandular density (Mostly fatty tissue with some scattered glandular tissue).",
        "C": "(C) Heterogeneously dense (Large portions of glandular tissue, which may obscure small masses).",
        "D": "(D) Extremely dense (Almost all glandular tissue; very high density, which can significantly obscure tumors)."
    }
    df["Breast_density_full"] = df["Breast density (ACR)"].map(density_map).fillna(df["Breast density (ACR)"])

    view_map = {
        "CC": "in craniocaudal (CC) view",
        "MLO": "in mediolateral oblique (MLO) view"
    }
    df["View_full"] = df["View"].map(view_map).fillna(df["View"])

    def generate_full_sentence(row):
        base_info = (
            f"This is a {row['Type_full']} {row['View_full']} image of the {row['Side_full']} "
            f"from a {row['Age']}-year-old patient. "
            f"The breast density is classified as {row['Breast_density_full']} "
            f"This case involves a {row['Single/Multiple']} lesion. "
        )
        if pd.notna(row["Mass density"]) and str(row["Mass density"]).strip():
            mass_info = f"The mass density is {row['Mass density']}. "
        elif pd.notna(row["Mass enhancement pattern"]) and str(row["Mass enhancement pattern"]).strip():
            mass_info = f"The mass enhancement pattern is {row['Mass enhancement pattern']}. "
        else:
            mass_info = ""
        shape_info = f"The mass shape is {row['Mass shape']} and the mass margin is {row['Mass margin']}. "
        findings_info = f"Findings include: {row['Findings']}."
        return base_info + mass_info + shape_info + findings_info

    df["description"] = df.apply(generate_full_sentence, axis=1)

    pathology_mapping = {"Benign": 0, "Malignant": 1}
    target_col = "Pathology Classification/ Follow up" if "Pathology Classification/ Follow up" in df.columns else "Findings"
    df["label"] = df[target_col].map(pathology_mapping)
    df = df[df["label"].notna()].reset_index(drop=True)

    if "Image_name" in df.columns and df["Image_name"].notna().any():
        def name_to_path(x):
            x = str(x).strip().replace("\\", "/")
            if not os.path.splitext(x)[1]:
                x += ".jpg"
            return os.path.join(image_dir, os.path.basename(x)).replace("\\", "/")
        df["image_path"] = df["Image_name"].apply(name_to_path)
    else:
        df["image_path"] = df.index.map(lambda i: os.path.join(image_dir, f"{i}.jpg").replace("\\", "/"))

    if "Image_name" in df.columns:
        df["patient_id"] = df["Image_name"].apply(lambda x: str(os.path.basename(x)).split("_")[0])
    else:
        df["patient_id"] = df["image_path"].apply(lambda x: os.path.basename(x).split("_")[0])

    df.to_csv(output_csv, index=False)
    print(f"Saved processed data to {output_csv} (Benign + Malignant only, CDEFIJKLMN with separate Mass density & enhancement pattern)")

if __name__ == "__main__":
    excel_path = "Radiology-manual-annotations_filled.xlsx"
    image_dir = "/ocean/projects/med200004p/yye2/CLIP/CEM/all_images"
    output_csv = "E2_two.csv"

    prepare_pmcclip_tab2text(excel_path, image_dir, output_csv)
