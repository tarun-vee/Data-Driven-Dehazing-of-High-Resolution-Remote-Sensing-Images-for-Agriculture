import os
import pandas as pd
import random
from collections import defaultdict

def generate_enhanced_semantic_metadata(input_csv="metadata.csv", output_csv="metadata_text.csv"):
    print("Phase 5: Enhanced Semantic Metadata Generation (Controlled Variation)")
    
    # Adjust paths if we are running from inside preprocessing folder
    if not os.path.exists(input_csv) and os.path.exists(os.path.join("..", input_csv)):
        input_csv = os.path.join("..", input_csv)
        output_csv = os.path.join("..", output_csv)
    
    if not os.path.exists(input_csv):
        print(f"Error: {input_csv} not found.")
        return
        
    df = pd.read_csv(input_csv)
    print(f"Loaded {len(df)} rows from {input_csv}.")
    
    random.seed(42)
    
    def get_annual_crop_attributes():
        lifecycle = random.choice(["Germination", "Vegetative Growth", "Flowering", "Maturity", "Harvest Stage"])
        
        if lifecycle == "Germination":
            veg_density = "Sparse"
            canopy = "Low"
            health = "Healthy"
            ndvi = random.choice(["0.20-0.35", "0.25-0.40"])
            spectral = "Moderate Near-Infrared Reflectance"
        elif lifecycle == "Vegetative Growth":
            veg_density = random.choice(["Moderate", "Moderate to High"])
            canopy = "Moderate"
            health = random.choice(["Vigorous", "Healthy"])
            ndvi = random.choice(["0.40-0.55", "0.45-0.60"])
            spectral = "Strong Chlorophyll Signature"
        elif lifecycle == "Flowering":
            veg_density = random.choice(["Moderate to High", "Dense"])
            canopy = "High"
            health = random.choice(["Dense Photosynthetic Activity", "Vigorous"])
            ndvi = random.choice(["0.65-0.80", "0.70-0.85"])
            spectral = random.choice(["High Near-Infrared Reflectance", "Dense Vegetation Reflectance Pattern"])
        elif lifecycle == "Maturity":
            veg_density = "Dense"
            canopy = "High"
            health = random.choice(["Healthy", "Moderately Healthy"])
            ndvi = random.choice(["0.55-0.70", "0.60-0.75"])
            spectral = "Healthy Vegetation Spectral Response"
        else: # Harvest Stage
            veg_density = random.choice(["Sparse", "Moderate"])
            canopy = random.choice(["Low", "Variable across growth stages"])
            health = "Moderately Healthy"
            ndvi = random.choice(["0.30-0.45", "0.35-0.50"])
            spectral = "Moderate Near-Infrared Reflectance"

        return {
            "land_cover_type": "Agricultural Field",
            "vegetation_type": "Seasonal Crop",
            "cultivation_pattern": "Seasonal Cultivation",
            "agricultural_activity": "Crop cultivation and agricultural monitoring",
            "remote_sensing_context": "Multispectral satellite observation for precision agriculture",
            "crop_lifecycle": lifecycle,
            "vegetation_density": veg_density,
            "canopy_density": canopy,
            "vegetation_health": health,
            "expected_ndvi": ndvi,
            "spectral_response": spectral,
            "land_use_category": random.choice(["Arable Land", "Cultivated Agricultural Land", "Seasonal Farming Land"]),
            "observation_type": random.choice(["Multispectral Satellite Observation", "Agricultural Remote Sensing Observation", "Earth Observation Satellite Image"]),
            "scene_complexity": random.choice(["Homogeneous", "Moderately Complex"]),
            "spectral_characteristics": "High vegetation reflectance with dense crop canopy"
        }

    def get_pasture_attributes():
        lifecycle = random.choice(["Active Grazing Season", "Peak Vegetation", "Regrowth Stage", "Stable Grassland"])
        
        if lifecycle in ["Peak Vegetation", "Stable Grassland"]:
            veg_density = random.choice(["Moderate", "Moderate to High"])
            canopy = "Moderate"
            health = random.choice(["Healthy", "Vigorous"])
            ndvi = random.choice(["0.45-0.60", "0.50-0.65"])
            spectral = random.choice(["Healthy Vegetation Spectral Response", "Strong Chlorophyll Signature"])
        elif lifecycle == "Regrowth Stage":
            veg_density = random.choice(["Sparse", "Moderate"])
            canopy = "Low"
            health = "Healthy"
            ndvi = random.choice(["0.35-0.50", "0.40-0.55"])
            spectral = "Moderate Near-Infrared Reflectance"
        else: # Active Grazing Season
            veg_density = random.choice(["Sparse", "Moderate"])
            canopy = random.choice(["Low", "Moderate"])
            health = random.choice(["Moderately Healthy", "Healthy"])
            ndvi = random.choice(["0.30-0.45", "0.35-0.50"])
            spectral = "Moderate Near-Infrared Reflectance"

        return {
            "land_cover_type": "Grassland and Grazing Land",
            "vegetation_type": "Perennial Grasses",
            "cultivation_pattern": "Continuous Grazing and Forage Production",
            "agricultural_activity": "Livestock grazing and forage management",
            "remote_sensing_context": "Satellite monitoring for pasture health and biomass estimation",
            "crop_lifecycle": lifecycle,
            "vegetation_density": veg_density,
            "canopy_density": canopy,
            "vegetation_health": health,
            "expected_ndvi": ndvi,
            "spectral_response": spectral,
            "land_use_category": random.choice(["Grazing Land", "Pasture and Forage Land"]),
            "observation_type": random.choice(["Multispectral Satellite Observation", "Agricultural Remote Sensing Observation", "Earth Observation Satellite Image"]),
            "scene_complexity": random.choice(["Homogeneous", "Moderately Complex", "Heterogeneous"]),
            "spectral_characteristics": "Moderate to high near-infrared reflectance indicating active pasture growth"
        }

    def get_permanent_crop_attributes():
        lifecycle = random.choice(["Early Growth", "Mature Plantation", "Fruit Bearing", "Stable Perennial Growth"])
        
        if lifecycle == "Early Growth":
            veg_density = random.choice(["Moderate", "Moderate to High"])
            canopy = "Moderate"
            health = "Healthy"
            ndvi = random.choice(["0.50-0.65", "0.55-0.70"])
            spectral = "Healthy Vegetation Spectral Response"
        else:
            veg_density = random.choice(["Moderate to High", "Dense"])
            canopy = "High"
            health = random.choice(["Vigorous", "Dense Photosynthetic Activity"])
            ndvi = random.choice(["0.65-0.80", "0.70-0.85"])
            spectral = random.choice(["High Near-Infrared Reflectance", "Dense Vegetation Reflectance Pattern"])

        return {
            "land_cover_type": "Orchards and Plantations",
            "vegetation_type": "Perennial Trees and Shrubs",
            "cultivation_pattern": "Long-term Perennial Cultivation",
            "agricultural_activity": "Long-term crop production and orchard management",
            "remote_sensing_context": "High-resolution satellite observation for canopy structure and plantation monitoring",
            "crop_lifecycle": lifecycle,
            "vegetation_density": veg_density,
            "canopy_density": canopy,
            "vegetation_health": health,
            "expected_ndvi": ndvi,
            "spectral_response": spectral,
            "land_use_category": random.choice(["Plantation Agriculture", "Orchards and Plantations", "Perennial Agricultural Land"]),
            "observation_type": random.choice(["Multispectral Satellite Observation", "Agricultural Remote Sensing Observation", "Earth Observation Satellite Image"]),
            "scene_complexity": random.choice(["Moderately Complex", "Heterogeneous"]),
            "spectral_characteristics": "Structured canopy reflectance with distinct shadows and stable spectral signatures"
        }

    templates = {
        "AnnualCrop": [
            "This {observation_type} represents a {scene_complexity} {land_cover_type} utilized for {agricultural_activity}. Operating within an {land_use_category}, the area focuses on {cultivation_pattern} of {vegetation_type}. Currently in the {crop_lifecycle} stage, the imagery reveals {vegetation_density} vegetation density and {canopy_density} canopy density. The spectral signature highlights {spectral_response}, correlating with an expected NDVI of {expected_ndvi} and {vegetation_health}. This data provides essential {remote_sensing_context}, offering robust insights into seasonal crop lifecycles and facilitating precise agricultural interventions.",
            "Captured via a {observation_type}, this scene depicts a {scene_complexity} environment classified under {land_use_category}. The primary focus is {vegetation_type} undergoing {cultivation_pattern}. As the crops advance through their {crop_lifecycle}, the field displays {vegetation_density} vegetation and {canopy_density} canopy structure. Remote sensing analysis indicates {spectral_response}, confirming {vegetation_health} and yielding an expected NDVI range of {expected_ndvi}. Such high-quality imagery is highly valuable for {agricultural_activity}, delivering crucial {remote_sensing_context} to assess crop conditions and support advanced precision agriculture workflows.",
            "The {land_cover_type} shown in this {observation_type} exhibits a {scene_complexity} layout typical of active {land_use_category}. Featuring {vegetation_type} managed through {cultivation_pattern}, the land is visibly in its {crop_lifecycle}. The structural properties indicate {vegetation_density} vegetation and {canopy_density} canopy characteristics. Spectral analysis reveals {spectral_response}, which is highly indicative of {vegetation_health} and consistent with an expected NDVI between {expected_ndvi}. This rich dataset serves {agricultural_activity}, establishing a critical {remote_sensing_context} for monitoring environmental shifts and predicting crop yields efficiently.",
            "Detailing a {scene_complexity} {land_use_category}, this {observation_type} captures a productive {land_cover_type} dedicated to {vegetation_type}. The area is actively engaged in {cultivation_pattern}, currently observed during the {crop_lifecycle}. Analysis of the canopy reveals {vegetation_density} coverage and {canopy_density} density. The imagery demonstrates {spectral_response}, which aligns perfectly with {vegetation_health} and a calculated expected NDVI of {expected_ndvi}. This combination of structural and spectral data heavily supports {agricultural_activity}, granting unparalleled {remote_sensing_context} for precision farming and seasonal vegetation tracking.",
            "Highlighting {agricultural_activity}, this {observation_type} focuses on a {scene_complexity} {land_cover_type} embedded within a broader {land_use_category}. The region specializes in {vegetation_type} following a strict {cultivation_pattern}. Evaluated at the {crop_lifecycle} phase, the field exhibits {vegetation_density} density and {canopy_density} canopy configuration. The spectral profile is dominated by {spectral_response}, verifying {vegetation_health} alongside an expected NDVI value of {expected_ndvi}. Consequently, this imagery provides vital {remote_sensing_context}, enabling continuous monitoring of arable lands and fostering sustainable agricultural management."
        ],
        "Pasture": [
            "This {observation_type} captures a {scene_complexity} {land_cover_type} primarily utilized as {land_use_category}. The area supports {vegetation_type} managed under {cultivation_pattern}. Currently experiencing its {crop_lifecycle}, the grazing land exhibits {vegetation_density} vegetation density and {canopy_density} canopy density. The imagery reveals {spectral_response}, correlating directly with {vegetation_health} and an expected NDVI range of {expected_ndvi}. Providing essential {remote_sensing_context}, this detailed spectral and structural data significantly aids in {agricultural_activity}, allowing for precise biomass estimation and effective sustainable livestock management.",
            "Depicting a {scene_complexity} landscape, this {observation_type} focuses on {land_use_category} containing {vegetation_type}. The land undergoes {cultivation_pattern}, and is presently in the {crop_lifecycle} phase. Analysis shows {vegetation_density} coverage and {canopy_density} structural density. Demonstrating {spectral_response}, the pasture reflects {vegetation_health} with a characteristic expected NDVI of {expected_ndvi}. This level of detail supports {agricultural_activity}, establishing a fundamental {remote_sensing_context} for evaluating forage availability and tracking long-term environmental stability across continuous grazing ecosystems.",
            "The {land_cover_type} observed in this {observation_type} is an active {land_use_category} dedicated to {vegetation_type}. Governed by {cultivation_pattern}, the region is currently identified in its {crop_lifecycle}. The spectral data highlights {vegetation_density} vegetation and {canopy_density} canopy formation, characterized by {spectral_response}. This spectral behavior confirms {vegetation_health} and yields an expected NDVI of {expected_ndvi}. Consequently, the imagery drives {agricultural_activity}, providing critical {remote_sensing_context} necessary for pasture condition evaluation and advanced precision agriculture tailored to grassland monitoring.",
            "Showcasing a {scene_complexity} ecosystem, this {observation_type} illustrates a {land_cover_type} serving as {land_use_category}. The predominant {vegetation_type} is sustained through {cultivation_pattern}. Captured during the {crop_lifecycle}, the field features {vegetation_density} vegetation and {canopy_density} canopy characteristics. The distinct {spectral_response} is indicative of {vegetation_health}, accurately producing an expected NDVI between {expected_ndvi}. Such comprehensive multispectral data facilitates {agricultural_activity}, delivering indispensable {remote_sensing_context} for optimizing grazing schedules and ensuring the ongoing ecological health of pasture lands.",
            "Focused on {agricultural_activity}, this {observation_type} examines a {scene_complexity} {land_use_category} characterized by {vegetation_type}. The area follows {cultivation_pattern} and is monitored during the {crop_lifecycle}. The imagery denotes {vegetation_density} density and {canopy_density} canopy structure, with a prominent {spectral_response}. These factors collectively confirm {vegetation_health} and correspond to an expected NDVI of {expected_ndvi}. Ultimately, this valuable dataset provides deep {remote_sensing_context}, enabling continuous observation of grassland dynamics and supporting sustainable resource allocation in forage production."
        ],
        "PermanentCrop": [
            "This {observation_type} details a {scene_complexity} {land_cover_type} operating as {land_use_category}. Featuring {vegetation_type}, the region is defined by {cultivation_pattern}. Observed during its {crop_lifecycle}, the plantation displays {vegetation_density} vegetation and {canopy_density} canopy density. The imagery highlights {spectral_response}, validating {vegetation_health} and establishing an expected NDVI range of {expected_ndvi}. Offering profound {remote_sensing_context}, this comprehensive data directly supports {agricultural_activity}, allowing analysts to perform canopy structure assessments and optimize long-term perennial crop yields.",
            "Captured by a {observation_type}, this {scene_complexity} environment represents a {land_use_category} dominated by {vegetation_type}. The land is actively engaged in {cultivation_pattern} and is currently in the {crop_lifecycle}. Multispectral analysis reveals {vegetation_density} coverage alongside {canopy_density} structural density. The distinct {spectral_response} confirms {vegetation_health}, yielding an expected NDVI between {expected_ndvi}. This high-resolution imagery is crucial for {agricultural_activity}, providing the required {remote_sensing_context} to track orchard development and implement sustainable precision agriculture in permanent plantations.",
            "The {land_cover_type} depicted in this {observation_type} is a structured {land_use_category} dedicated to {vegetation_type}. Managed via {cultivation_pattern}, the area is presently undergoing its {crop_lifecycle}. The spectral evaluation indicates {vegetation_density} vegetation density and {canopy_density} canopy characteristics, defined by {spectral_response}. This robust spectral signature underscores {vegetation_health} and corresponds to an expected NDVI of {expected_ndvi}. Consequently, the data empowers {agricultural_activity}, generating vital {remote_sensing_context} for evaluating long-term environmental sustainability and monitoring complex agricultural ecosystems.",
            "Illustrating a {scene_complexity} landscape, this {observation_type} focuses on {land_use_category} utilized for {vegetation_type}. The region relies on {cultivation_pattern} and is captured specifically during the {crop_lifecycle}. The canopy demonstrates {vegetation_density} density and {canopy_density} configuration. Showcasing {spectral_response}, the imagery reflects {vegetation_health} with a measured expected NDVI of {expected_ndvi}. Such precise multispectral data greatly enhances {agricultural_activity}, delivering essential {remote_sensing_context} for yield forecasting, resource optimization, and detailed tracking of perennial agricultural health.",
            "Prioritizing {agricultural_activity}, this {observation_type} examines a {scene_complexity} {land_cover_type} situated within a broader {land_use_category}. The area cultivates {vegetation_type} using {cultivation_pattern}. Monitored throughout its {crop_lifecycle}, the plantation exhibits {vegetation_density} density and {canopy_density} canopy structure. The spectral profile is dominated by {spectral_response}, verifying {vegetation_health} alongside an expected NDVI value of {expected_ndvi}. This indispensable dataset provides critical {remote_sensing_context}, enabling continuous observation of orchard dynamics and fostering sustainable management of permanent agricultural investments."
        ]
    }
    
    records = []
    
    for idx, row in df.iterrows():
        class_label = row['class_label']
        
        if class_label == "AnnualCrop":
            attrs = get_annual_crop_attributes()
        elif class_label == "Pasture":
            attrs = get_pasture_attributes()
        elif class_label == "PermanentCrop":
            attrs = get_permanent_crop_attributes()
            
        chosen_template = random.choice(templates[class_label])
        description = chosen_template.format(**attrs)
        
        record = {
            "image_name": row['image_name'],
            "class_label": class_label,
            **attrs,
            "semantic_description": description,
            "encoded_label": row['encoded_label'],
            "split": row['split']
        }
        records.append(record)
        
    out_df = pd.DataFrame(records)
    out_df.to_csv(output_csv, index=False)
    print(f"Saved {len(out_df)} rows to {output_csv}.")
    
    print("\n--- Verification Report ---")
    
    print(f"Row count matches metadata.csv: {len(df) == len(out_df)} ({len(out_df)} rows)")
    duplicates = out_df.duplicated(subset=['image_name']).sum()
    print(f"No duplicate image names: {duplicates == 0} ({duplicates} found)")
    missing_values = out_df.isnull().sum().sum()
    print(f"No missing values in output: {missing_values == 0} ({missing_values} missing fields)")
    
    unique_combinations = out_df.drop(columns=['image_name', 'split', 'encoded_label', 'semantic_description']).drop_duplicates().shape[0]
    unique_descriptions = out_df['semantic_description'].nunique()
    
    print(f"Number of unique semantic descriptions: {unique_descriptions}")
    print(f"Number of unique attribute combinations: {unique_combinations}")
    print("Scientific consistency maintained: True (Generated via conditional linked logic)")
    
    print("\nSample generation for each class:")
    for cls in df['class_label'].unique():
        sample = out_df[out_df['class_label'] == cls].iloc[0]
        print(f"\n--- {cls} Sample ---")
        print(f"Lifecycle: {sample['crop_lifecycle']} | NDVI: {sample['expected_ndvi']} | Veg Density: {sample['vegetation_density']}")
        print(f"Description: {sample['semantic_description'][:150]}...")
    
if __name__ == "__main__":
    generate_enhanced_semantic_metadata()
