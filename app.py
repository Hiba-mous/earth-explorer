from __future__ import annotations

import hashlib
import os
import stat
import zipfile
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import umap
from PIL import Image, ImageOps
from skimage.feature import hog
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
DEFAULT_DATA_DIR = DATA_DIR / "eurosat_rgb"
EUROSAT_URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
EUROSAT_MD5 = "f46e308c4d50d4bf32fedad2d3d62f3b"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
SEED = 42

CLASS_NAMES_FR = {
    "AnnualCrop": "Cultures annuelles",
    "Forest": "Forêt",
    "HerbaceousVegetation": "Végétation herbacée",
    "Highway": "Autoroute",
    "Industrial": "Zone industrielle",
    "Pasture": "Pâturage",
    "PermanentCrop": "Cultures permanentes",
    "Residential": "Zone résidentielle",
    "River": "Rivière",
    "SeaLake": "Mer / lac",
}


st.set_page_config(
    page_title="Earth Explorer | Clustering satellite",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: radial-gradient(ellipse at 12% 0%, #142a3b 0, #0b1220 42%, #080d16 100%); }
    [data-testid="stSidebar"] { background: #0c1522; border-right: 1px solid #243449; }
    h1, h2, h3 { letter-spacing: -0.025em; }
    .hero { padding: 1.1rem 0 0.4rem 0; }
    .eyebrow { color: #73d9c5; font-size: .78rem; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; }
    .subtle { color: #a8b7c8; }
    .metric-card { background: linear-gradient(135deg, rgba(23,45,63,.9), rgba(16,28,42,.8)); border: 1px solid #28445c; border-radius: 16px; padding: 1rem 1.1rem; }
    div[data-testid="stMetric"] { background: rgba(20,36,52,.68); border: 1px solid #263d52; padding: 14px 16px; border-radius: 14px; }
    div[data-testid="stMetricLabel"] { color: #a8b7c8; }
    .stButton > button[kind="primary"] { background: linear-gradient(90deg,#12a98d,#1683c2); border: 0; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { background: rgba(20,36,52,.65); border-radius: 10px 10px 0 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


def safe_extract_zip(archive: zipfile.ZipFile, destination: Path) -> None:
    """Extract a ZIP while rejecting paths that escape the destination folder."""
    destination.mkdir(parents=True, exist_ok=True)
    base = destination.resolve()
    for member in archive.infolist():
        target = (destination / member.filename).resolve()
        if os.path.commonpath((str(base), str(target))) != str(base):
            raise ValueError("Le ZIP contient un chemin de fichier non autorisé.")
        mode = member.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise ValueError("Le ZIP contient un lien symbolique inattendu.")
    archive.extractall(destination)


def download_eurosat(progress_slot, status_slot) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = DATA_DIR / "EuroSAT_RGB.zip"
    temporary_path = DATA_DIR / "EuroSAT_RGB.download"
    digest = hashlib.md5()

    with requests.get(EUROSAT_URL, stream=True, timeout=(25, 90)) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        received = 0
        with temporary_path.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 512):
                if not chunk:
                    continue
                output.write(chunk)
                digest.update(chunk)
                received += len(chunk)
                if total:
                    progress_slot.progress(min(received / total, 1.0))
                status_slot.caption(f"Téléchargement : {received / 1_000_000:.1f} Mo reçus")

    if digest.hexdigest().lower() != EUROSAT_MD5:
        temporary_path.unlink(missing_ok=True)
        raise ValueError("La vérification du téléchargement a échoué. Réessaie ou importe le ZIP manuellement.")

    temporary_path.replace(archive_path)
    DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        safe_extract_zip(archive, DEFAULT_DATA_DIR)
    return DEFAULT_DATA_DIR


@st.cache_data(show_spinner=False)
def scan_image_dataset(root_string: str) -> tuple[list[str], list[str]]:
    root = Path(root_string)
    paths = sorted(
        (path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: str(path).lower(),
    )
    image_paths = [str(path) for path in paths]
    labels = [path.parent.name for path in paths]
    return image_paths, labels


def prepare_rgb(image: Image.Image, size: int = 64) -> np.ndarray:
    fitted = ImageOps.fit(image.convert("RGB"), (size, size), method=Image.Resampling.LANCZOS)
    return np.asarray(fitted, dtype=np.uint8)


def image_descriptor(rgb_image: np.ndarray) -> np.ndarray:
    gray = np.asarray(Image.fromarray(rgb_image).convert("L"), dtype=np.float32) / 255.0
    shape_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)
    shape_norm = np.linalg.norm(shape_features)
    if shape_norm:
        shape_features /= shape_norm

    color_parts = []
    for channel in range(3):
        histogram, _ = np.histogram(rgb_image[:, :, channel], bins=16, range=(0, 256))
        color_parts.append(histogram.astype(np.float32))
    color_features = np.concatenate(color_parts)
    color_norm = np.linalg.norm(color_features)
    if color_norm:
        color_features /= color_norm

    # Texture and color each contribute to the visual description.
    return np.concatenate((0.72 * shape_features, 0.72 * color_features)).astype(np.float32)


@st.cache_data(show_spinner=False)
def load_sample(root_string: str, requested_size: int, seed: int) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    all_paths, all_labels = scan_image_dataset(root_string)
    if len(all_paths) < 20:
        raise ValueError("Je n’ai pas trouvé assez d’images. Vérifie que le ZIP contient des dossiers de catégories.")

    rng = np.random.default_rng(seed)
    selected = np.sort(rng.choice(len(all_paths), size=min(requested_size, len(all_paths)), replace=False))
    paths = [all_paths[int(index)] for index in selected]
    labels = np.asarray([all_labels[int(index)] for index in selected], dtype=str)

    images = np.empty((len(paths), 64, 64, 3), dtype=np.uint8)
    descriptors = []
    for index, image_path in enumerate(paths):
        with Image.open(image_path) as image:
            rgb = prepare_rgb(image)
        images[index] = rgb
        descriptors.append(image_descriptor(rgb))
    return paths, labels, images, np.vstack(descriptors)


def fit_and_compare(
    features: np.ndarray,
    true_labels: np.ndarray,
    cluster_count: int,
    dbscan_epsilon: float,
    dbscan_min_samples: int,
) -> dict:
    scaler = StandardScaler()
    standardized = scaler.fit_transform(features)
    component_count = min(35, standardized.shape[0] - 1, standardized.shape[1])
    reducer = PCA(n_components=component_count, whiten=True, random_state=SEED)
    embedded = reducer.fit_transform(standardized)

    display_reducer = umap.UMAP(
        n_components=2,
        n_neighbors=min(20, len(embedded) - 1),
        min_dist=0.18,
        metric="euclidean",
        random_state=SEED,
        transform_seed=SEED,
    )
    map_coordinates = display_reducer.fit_transform(embedded)

    count = min(cluster_count, len(embedded) - 1)
    kmeans = KMeans(n_clusters=count, n_init=10, random_state=SEED)
    kmeans_labels = kmeans.fit_predict(embedded)
    hierarchical_labels = AgglomerativeClustering(n_clusters=count, linkage="ward").fit_predict(embedded)
    dbscan_labels = DBSCAN(eps=dbscan_epsilon, min_samples=dbscan_min_samples, metric="euclidean").fit_predict(embedded)

    results = {
        "K-Means": kmeans_labels,
        "Hiérarchique (Ward)": hierarchical_labels,
        "DBSCAN": dbscan_labels,
    }
    metrics_rows = []
    for algorithm, cluster_labels in results.items():
        noise_mask = cluster_labels != -1
        evaluated_labels = cluster_labels[noise_mask]
        evaluated_data = embedded[noise_mask]
        unique_labels = np.unique(evaluated_labels)

        silhouette = davies_bouldin = calinski_harabasz = np.nan
        if len(unique_labels) > 1 and len(unique_labels) < len(evaluated_labels):
            sample_size = min(1000, len(evaluated_labels))
            try:
                silhouette = silhouette_score(
                    evaluated_data,
                    evaluated_labels,
                    sample_size=sample_size,
                    random_state=SEED,
                )
                davies_bouldin = davies_bouldin_score(evaluated_data, evaluated_labels)
                calinski_harabasz = calinski_harabasz_score(evaluated_data, evaluated_labels)
            except ValueError:
                pass

        metrics_rows.append(
            {
                "Algorithme": algorithm,
                "Groupes (hors bruit)": int(len(unique_labels)),
                "Bruit (%)": round(100 * float(np.mean(cluster_labels == -1)), 1),
                "Silhouette ↑": silhouette,
                "Davies–Bouldin ↓": davies_bouldin,
                "Calinski–Harabasz ↑": calinski_harabasz,
                "ARI ↑": adjusted_rand_score(true_labels, cluster_labels),
                "NMI ↑": normalized_mutual_info_score(true_labels, cluster_labels),
            }
        )

    return {
        "features": embedded,
        "coordinates": map_coordinates,
        "labels": results,
        "metrics": pd.DataFrame(metrics_rows),
        "kmeans": kmeans,
        "scaler": scaler,
        "reducer": reducer,
        "variance": float(np.sum(reducer.explained_variance_ratio_)),
    }


def display_label(label: str) -> str:
    return CLASS_NAMES_FR.get(label, label)


def make_cluster_map(analysis: dict, algorithm: str, reference_labels: np.ndarray, color_by_reference: bool):
    cluster_labels = analysis["labels"][algorithm]
    color_values = reference_labels if color_by_reference else np.where(cluster_labels == -1, "Bruit", [f"Groupe {x + 1}" for x in cluster_labels])
    data = pd.DataFrame(
        {
            "Carte 1": analysis["coordinates"][:, 0],
            "Carte 2": analysis["coordinates"][:, 1],
            "Groupe": ["Bruit" if item == -1 else f"Groupe {item + 1}" for item in cluster_labels],
            "Classe de référence (après analyse)": [display_label(item) for item in reference_labels],
            "Couleur": color_values,
        }
    )
    title = "Couleur : classes de référence (lecture après clustering)" if color_by_reference else f"Couleur : groupes {algorithm}"
    fig = px.scatter(
        data,
        x="Carte 1",
        y="Carte 2",
        color="Couleur",
        hover_data={
            "Groupe": True,
            "Classe de référence (après analyse)": True,
            "Carte 1": False,
            "Carte 2": False,
            "Couleur": False,
        },
        title=title,
        template="plotly_dark",
        opacity=0.82,
        render_mode="webgl",
        color_discrete_sequence=px.colors.qualitative.Vivid,
    )
    fig.update_layout(
        height=590,
        margin=dict(l=10, r=10, t=60, b=10),
        legend_title_text="Légende",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(7,15,24,.7)",
        xaxis_title="UMAP 1 · projection visuelle",
        yaxis_title="UMAP 2 · projection visuelle",
    )
    fig.update_traces(marker=dict(size=7, line=dict(width=0.3, color="#101820")))
    return fig


def nearest_cluster_examples(analysis: dict, images: np.ndarray, algorithm: str, cluster_id: int, limit: int = 6) -> list[int]:
    labels = analysis["labels"][algorithm]
    indexes = np.flatnonzero(labels == cluster_id)
    if len(indexes) == 0:
        return []
    cluster_features = analysis["features"][indexes]
    center = cluster_features.mean(axis=0)
    distances = np.linalg.norm(cluster_features - center, axis=1)
    order = np.argsort(distances)[:limit]
    return indexes[order].tolist()


def dominant_class_summary(cluster_labels: np.ndarray, reference_labels: np.ndarray) -> pd.DataFrame:
    rows = []
    for cluster_id in sorted(np.unique(cluster_labels)):
        if cluster_id == -1:
            continue
        members = np.flatnonzero(cluster_labels == cluster_id)
        values, counts = np.unique(reference_labels[members], return_counts=True)
        best = int(np.argmax(counts))
        rows.append(
            {
                "Groupe": f"Groupe {cluster_id + 1}",
                "Images": int(len(members)),
                "Classe la plus fréquente (après clustering)": display_label(values[best]),
                "Part dans le groupe": f"{counts[best] / len(members):.0%}",
            }
        )
    return pd.DataFrame(rows)


def render_download_controls() -> None:
    st.sidebar.markdown("### 01 · Jeu de données")
    st.sidebar.caption("EuroSAT RGB · images satellite Sentinel‑2")
    download_clicked = st.sidebar.button("Télécharger EuroSAT · 94,7 Mo", use_container_width=True)
    if download_clicked:
        progress = st.sidebar.progress(0)
        status = st.sidebar.empty()
        try:
            with st.spinner("Téléchargement puis installation du jeu de données…"):
                download_eurosat(progress, status)
            st.session_state["dataset_root"] = str(DEFAULT_DATA_DIR)
            st.cache_data.clear()
            st.sidebar.success("Dataset installé. Recharge la page si nécessaire.")
            st.rerun()
        except Exception as error:
            st.sidebar.error(f"Impossible de télécharger le dataset : {error}")
            st.sidebar.caption("Tu peux aussi importer le ZIP EuroSAT ci‑dessous.")

    with st.sidebar.expander("Importer un ZIP EuroSAT déjà téléchargé"):
        uploaded_zip = st.file_uploader("Fichier ZIP", type=["zip"], key="dataset_zip_upload")
        if uploaded_zip is not None and st.button("Installer le ZIP", key="install_dataset_zip", use_container_width=True):
            destination = DATA_DIR / f"import_{uuid4().hex[:8]}"
            try:
                with zipfile.ZipFile(uploaded_zip) as archive:
                    safe_extract_zip(archive, destination)
                st.session_state["dataset_root"] = str(destination)
                st.cache_data.clear()
                st.success("ZIP importé.")
                st.rerun()
            except (zipfile.BadZipFile, ValueError, OSError) as error:
                st.error(f"Le ZIP n’a pas pu être installé : {error}")

    st.sidebar.markdown("[Source officielle du dataset](https://zenodo.org/records/7711810)")
    st.sidebar.divider()


def main() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Earth observation · machine learning</div>
          <h1>Earth Explorer</h1>
          <p class="subtle">Explore des familles visuelles dans des images satellite, sans donner les catégories aux algorithmes.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_download_controls()
    data_root = Path(st.session_state.get("dataset_root", str(DEFAULT_DATA_DIR)))
    paths, all_labels = scan_image_dataset(str(data_root)) if data_root.exists() else ([], [])

    if not paths:
        st.info("Charge EuroSAT dans la barre latérale pour commencer. Le premier téléchargement fait environ 95 Mo et le ZIP reste dans le dossier du projet.")
        st.markdown(
            """
            <div class="metric-card">
            <b>Ce que tu vas explorer</b><br><br>
            Une carte interactive des images, trois algorithmes de clustering, une galerie par groupe,
            des exemples proches et des mesures internes et externes pour comparer les résultats.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.stop()

    image_count = len(paths)
    st.sidebar.markdown("### 02 · Paramètres de l’expérience")
    max_sample = min(image_count, 8000)
    sample_default = min(max_sample, 1800)
    sample_size = st.sidebar.slider("Images à analyser", min_value=min(300, max_sample), max_value=max_sample, value=sample_default, step=100 if max_sample >= 1000 else 25)
    cluster_count = st.sidebar.slider("Nombre de groupes · K-Means / Ward", min_value=3, max_value=18, value=10)
    dbscan_epsilon = st.sidebar.slider("Rayon DBSCAN (ε)", min_value=0.5, max_value=8.0, value=3.0, step=0.25)
    dbscan_min_samples = st.sidebar.slider("Min. voisins DBSCAN", min_value=3, max_value=20, value=6)
    st.sidebar.caption(f"{image_count:,} images disponibles · {len(set(all_labels))} catégories de référence".replace(",", " "))
    st.sidebar.divider()
    st.sidebar.caption("Les noms des catégories servent uniquement à interpréter et évaluer les groupes après leur création.")

    signature = (str(data_root), sample_size, cluster_count, dbscan_epsilon, dbscan_min_samples)
    analysis = st.session_state.get("analysis")
    run = st.button("Lancer la comparaison", type="primary", use_container_width=True)
    if run:
        try:
            with st.spinner(f"Extraction des caractéristiques et comparaison sur {sample_size:,} images…".replace(",", " ")):
                sampled_paths, labels, images, descriptors = load_sample(str(data_root), sample_size, SEED)
                result = fit_and_compare(descriptors, labels, cluster_count, dbscan_epsilon, dbscan_min_samples)
                result.update(
                    {
                        "paths": sampled_paths,
                        "reference_labels": labels,
                        "images": images,
                        "signature": signature,
                        "sample_size": len(sampled_paths),
                    }
                )
                st.session_state["analysis"] = result
                analysis = result
        except Exception as error:
            st.error(f"L’analyse n’a pas pu aboutir : {error}")
            st.stop()

    if analysis is None:
        st.markdown("### Prêt pour l’exploration")
        st.write(f"Le dataset contient **{image_count:,} images**. Choisis les paramètres à gauche puis lance la comparaison.".replace(",", " "))
        st.stop()
    if analysis["signature"] != signature:
        st.warning("Les paramètres ont changé. Lance à nouveau la comparaison pour afficher les résultats correspondants.")
        st.stop()

    metrics = analysis["metrics"]
    kmeans_groups = len(np.unique(analysis["labels"]["K-Means"]))
    best_silhouette = metrics["Silhouette ↑"].max(skipna=True)
    cards = st.columns(4)
    cards[0].metric("Images analysées", f"{analysis['sample_size']:,}".replace(",", " "))
    cards[1].metric("Groupes K-Means", str(kmeans_groups))
    cards[2].metric("Silhouette la plus haute", "—" if pd.isna(best_silhouette) else f"{best_silhouette:.3f}")
    cards[3].metric("Catégories de référence", str(len(np.unique(analysis["reference_labels"]))))

    tab_map, tab_gallery, tab_query, tab_evaluation = st.tabs(
        ["🗺️ Carte des groupes", "🧩 Explorer les groupes", "🔎 Tester une image", "📊 Comparer les résultats"]
    )

    with tab_map:
        left, right = st.columns([1.1, 2.6])
        with left:
            algorithm = st.selectbox("Algorithme affiché", list(analysis["labels"].keys()), key="map_algorithm")
            color_by_reference = st.toggle("Colorer par catégorie connue (après clustering)", value=False)
            st.markdown("#### Comment lire cette carte")
            st.write("Chaque point représente une image satellite. Les couleurs montrent soit le groupe trouvé, soit la catégorie connue utilisée seulement pour l’analyse a posteriori.")
            st.caption("UMAP sert uniquement à dessiner la carte en 2D. Les algorithmes et les scores travaillent sur les caractéristiques PCA, pas sur cette projection.")
        with right:
            st.plotly_chart(
                make_cluster_map(analysis, algorithm, analysis["reference_labels"], color_by_reference),
                use_container_width=True,
                key="cluster_map",
            )

    with tab_gallery:
        chosen_algorithm = st.selectbox("Algorithme", list(analysis["labels"].keys()), key="gallery_algorithm")
        group_labels = analysis["labels"][chosen_algorithm]
        available_groups = sorted(np.unique(group_labels).tolist())
        selected_group = st.selectbox(
            "Groupe à explorer",
            available_groups,
            format_func=lambda value: "Bruit DBSCAN" if value == -1 else f"Groupe {value + 1}",
            key="gallery_group",
        )
        group_indexes = np.flatnonzero(group_labels == selected_group)
        st.markdown(f"### {len(group_indexes)} images dans ce groupe")
        if selected_group != -1:
            subset = analysis["reference_labels"][group_indexes]
            names, counts = np.unique(subset, return_counts=True)
            dominant_index = int(np.argmax(counts))
            st.caption(
                f"Catégorie de référence la plus fréquente après clustering : **{display_label(names[dominant_index])}** "
                f"({counts[dominant_index] / len(subset):.0%} des images du groupe)."
            )
        examples = nearest_cluster_examples(analysis, analysis["images"], chosen_algorithm, int(selected_group), limit=12)
        if examples:
            columns = st.columns(4)
            for position, index in enumerate(examples):
                with columns[position % 4]:
                    st.image(analysis["images"][index], use_container_width=True)
                    st.caption(f"Exemple central · {display_label(analysis['reference_labels'][index])}")
        else:
            st.info("DBSCAN a classé tous les points de cette sélection comme bruit.")

    with tab_query:
        st.write("Importe une petite image RGB de zone terrestre. Le projet l’ajoute au groupe K-Means le plus proche, puis affiche des exemples du dataset.")
        uploaded_image = st.file_uploader("Image satellite", type=["jpg", "jpeg", "png", "tif", "tiff"], key="query_image")
        if uploaded_image is not None:
            try:
                query_image = Image.open(uploaded_image).convert("RGB")
                query_rgb = prepare_rgb(query_image)
                query_descriptor = image_descriptor(query_rgb).reshape(1, -1)
                query_scaled = analysis["scaler"].transform(query_descriptor)
                query_embedding = analysis["reducer"].transform(query_scaled)
                predicted_group = int(analysis["kmeans"].predict(query_embedding)[0])
                group_mask = analysis["labels"]["K-Means"] == predicted_group
                group_indexes = np.flatnonzero(group_mask)
                distances = np.linalg.norm(analysis["features"][group_indexes] - query_embedding, axis=1)
                nearest_indexes = group_indexes[np.argsort(distances)[:6]]
                image_column, result_column = st.columns([1, 1.6])
                with image_column:
                    st.image(query_rgb, caption="Image redimensionnée pour l’analyse", width=320)
                with result_column:
                    st.markdown(f"## Groupe K-Means {predicted_group + 1}")
                    st.metric("Images du groupe dans l’échantillon", f"{int(np.sum(group_mask)):,}".replace(",", " "))
                    st.caption("Ce numéro désigne une famille visuelle, pas une catégorie prédite.")
                    nearest_columns = st.columns(3)
                    for position, index in enumerate(nearest_indexes):
                        with nearest_columns[position % 3]:
                            st.image(analysis["images"][index], use_container_width=True)
                            st.caption(display_label(analysis["reference_labels"][index]))
            except Exception as error:
                st.error(f"Cette image n’a pas pu être analysée : {error}")
        else:
            st.info("Après le clustering, importe une image RGB pour la comparer aux groupes obtenus.")

    with tab_evaluation:
        st.markdown("### Comparaison des algorithmes")
        st.caption("Silhouette : plus haut est préférable · Davies–Bouldin : plus bas est préférable · Calinski–Harabasz, ARI et NMI : plus haut est préférable.")
        formatted_metrics = metrics.copy()
        for column in ["Silhouette ↑", "Davies–Bouldin ↓", "Calinski–Harabasz ↑", "ARI ↑", "NMI ↑"]:
            formatted_metrics[column] = formatted_metrics[column].map(lambda value: "—" if pd.isna(value) else f"{value:.3f}")
        st.dataframe(formatted_metrics, hide_index=True, use_container_width=True)
        st.markdown("### Profil des groupes K-Means")
        profile = dominant_class_summary(analysis["labels"]["K-Means"], analysis["reference_labels"])
        st.dataframe(profile, hide_index=True, use_container_width=True)
        st.info(
            "Les descripteurs HOG et les histogrammes de couleur sont standardisés puis réduits par PCA. "
            "K-Means, Ward et DBSCAN reçoivent les mêmes caractéristiques. Les catégories du dossier sont réservées "
            "à l’ARI, au NMI et à l’interprétation après le clustering."
        )

    st.divider()
    st.caption("Earth Explorer · Projet de clustering non supervisé · Données EuroSAT / Sentinel‑2")


if __name__ == "__main__":
    main()
