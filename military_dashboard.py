import streamlit as st
import pandas as pd
import plotly.express as px
import os
from PIL import Image
from PIL import Image, ImageDraw, ImageFont
import yaml
from pathlib import Path
import numpy as np
import time

# --- Configuration ---
st.set_page_config(
    page_title="TriNetra // The Third Eye",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Constants ---
DEFAULT_CLASSES = {
    0: 'camouflage_soldier', 1: 'weapon', 2: 'military_tank', 3: 'military_truck', 
    4: 'military_vehicle', 5: 'civilian', 6: 'soldier', 7: 'civilian_vehicle', 
    8: 'military_artillery', 9: 'trench', 10: 'military_aircraft', 11: 'military_warship'
}

SUPPORTED_FORMATS = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff')

# --- Premium "Command Center" CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&display=swap');

    /* Global Theme */
    .stApp {
        background-color: #050505;
        background-image: 
            radial-gradient(circle at 50% 50%, #111 0%, #000 100%),
            linear-gradient(rgba(0, 255, 255, 0.03) 1px, transparent 1px),
            linear-gradient(90deg, rgba(0, 255, 255, 0.03) 1px, transparent 1px);
        background-size: 100% 100%, 20px 20px, 20px 20px;
        color: #0ff;
        font-family: 'Share Tech Mono', monospace;
    }
    
    /* Typography */
    h1, h2, h3, h4, h5, h6, .stMarkdown, .stText, p, div {
        font-family: 'Share Tech Mono', monospace !important;
        color: #e0f7fa !important;
        text-shadow: 0 0 5px rgba(0, 255, 255, 0.3);
    }
    
    h1 {
        border-bottom: 2px solid #0ff;
        padding-bottom: 10px;
        text-transform: uppercase;
        letter-spacing: 2px;
    }

    /* Metrics Cards */
    div[data-testid="metric-container"] {
        background: rgba(0, 20, 40, 0.8);
        border: 1px solid #0ff;
        box-shadow: 0 0 15px rgba(0, 255, 255, 0.2), inset 0 0 20px rgba(0, 255, 255, 0.05);
        border-radius: 4px;
        padding: 15px;
        position: relative;
        overflow: hidden;
    }
    div[data-testid="metric-container"]::before {
        content: "";
        position: absolute;
        top: 0; left: 0; width: 10px; height: 10px;
        border-top: 2px solid #0ff;
        border-left: 2px solid #0ff;
    }
    div[data-testid="metric-container"]::after {
        content: "";
        position: absolute;
        bottom: 0; right: 0; width: 10px; height: 10px;
        border-bottom: 2px solid #0ff;
        border-right: 2px solid #0ff;
    }
    div[data-testid="metric-container"] label {
        color: #00bcd4 !important;
        font-size: 0.9rem !important;
        text-transform: uppercase;
    }
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        color: #fff !important;
        font-size: 2rem !important;
        text-shadow: 0 0 10px #0ff;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #000;
        border-right: 1px solid #333;
    }
    
    /* Buttons */
    .stButton>button {
        background: transparent;
        border: 1px solid #0ff;
        color: #0ff;
        border-radius: 0px;
        text-transform: uppercase;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background: rgba(0, 255, 255, 0.1);
        box-shadow: 0 0 15px rgba(0, 255, 255, 0.4);
        border-color: #fff;
        color: #fff;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(0, 255, 255, 0.05);
        border: 1px solid #005662;
        color: #00bcd4;
        border-radius: 0;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(0, 255, 255, 0.15) !important;
        border: 1px solid #0ff !important;
        color: #fff !important;
        box-shadow: 0 0 10px rgba(0, 255, 255, 0.2);
    }
    
    /* Plotly Charts */
    .js-plotly-plot .plotly .modebar {
        orientation: v;
        top: 0;
        right: -30px;
    }

</style>
""", unsafe_allow_html=True)

# --- Logic ---

def load_classes(dataset_path):
    """Loads class mapping from YAML or returns default."""
    # Search for yaml
    possible_paths = [
        Path(dataset_path) / 'military_dataset.yaml',
        Path(dataset_path) / 'military_object_dataset' / 'military_dataset.yaml',
        Path(dataset_path).parent / 'military_dataset.yaml'
    ]
    for p in possible_paths:
        if p.exists():
            try:
                with open(p, 'r') as f:
                    config = yaml.safe_load(f)
                    if 'names' in config:
                        return {k: v for k, v in config['names'].items()}
            except:
                pass
    return DEFAULT_CLASSES

def draw_bboxes(image_path, label_path, class_map):
    """Draws bounding boxes on an image (PIL)."""
    try:
        img = Image.open(image_path).convert("RGBA")
        draw = ImageDraw.Draw(img)
        width, height = img.size
        
        # Overlay for "Scan Line" effect (optional, keep it clean for now)
        # overlay = Image.new('RGBA', img.size, (0, 40, 0, 30))
        # img = Image.alpha_composite(img, overlay)
        # draw = ImageDraw.Draw(img)

        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                lines = f.readlines()
                
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    x_c, y_c, w, h = map(float, parts[1:5])
                    
                    # YOLO to Pixels
                    x1 = int((x_c - w/2) * width)
                    y1 = int((y_c - h/2) * height)
                    x2 = int((x_c + w/2) * width)
                    y2 = int((y_c + h/2) * height)
                    
                    # Color based on class ID (hash)
                    color_hue = (cls_id * 50) % 360
                    color = f"hsl({color_hue}, 100%, 50%)"
                    
                    # Draw Box
                    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                    
                    # Draw Label Background
                    cls_name = class_map.get(cls_id, str(cls_id))
                    text = f"{cls_name} | {(w*h):.2f}"
                    
                    # Use default font if custom font fails loading (rare in streamlit cloud but robust locally)
                    try:
                        font = ImageFont.truetype("arial.ttf", 15)
                    except:
                        font = ImageFont.load_default()
                        
                    left, top, right, bottom = draw.textbbox((x1, y1), text, font=font)
                    draw.rectangle((left-2, top-2, right+2, bottom+2), fill=color)
                    draw.text((x1, y1), text, fill="black", font=font)
                    
        return img
    except Exception as e:
        return None

@st.cache_data
def load_data(folder_path):
    """
    Detailed recursive scan. Returns DataFrame + list of all bounding boxes for heatmap.
    """
    if not os.path.exists(folder_path):
        return None, None, "Path does not exist.", None

    class_map = load_classes(folder_path)
    files_data = []
    bboxes_data = [] # For Heatmap: [x_center, y_center, class_name]

    image_extensions = set(SUPPORTED_FORMATS)
    
    # Progress Loop
    all_files = []
    for root, _, fs in os.walk(folder_path):
        for f in fs:
            if os.path.splitext(f)[1].lower() in image_extensions:
                all_files.append(Path(root) / f)
                
    if not all_files:
        return None, None, "No images found.", class_map

    prog = st.progress(0)
    for idx, path_obj in enumerate(all_files):
        try:
            # Metadata
            # Dims from PIL (lazy)
            with Image.open(path_obj) as img:
                w, h = img.size
                fmt = img.format
            
            # Label Finding
            label_file = None
            if path_obj.parent.name == 'images':
                possible_label = path_obj.parent.parent / 'labels' / (path_obj.stem + '.txt')
                if possible_label.exists():
                    label_file = possible_label
            if not label_file:
                possible_label = path_obj.with_suffix('.txt')
                if possible_label.exists():
                    label_file = possible_label
            
            # Processing Label
            main_class = "Unlabeled"
            obj_count = 0
            
            if label_file:
                with open(label_file, 'r') as f:
                    lines = f.readlines()
                    obj_count = len(lines)
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls_id = int(parts[0])
                            
                            # For DataFrame (Just take the first/most prominent or just list "Multiple")
                            if main_class == "Unlabeled":
                                main_class = class_map.get(cls_id, str(cls_id))
                            elif main_class != "Multiple" and main_class != class_map.get(cls_id, str(cls_id)):
                                main_class = "Multiple"
                                
                            # For Heatmap
                            # YOLO format is normalized 0-1, perfect for generic heatmap
                            bboxes_data.append({
                                'x': float(parts[1]),
                                'y': float(parts[2]),
                                'class': class_map.get(cls_id, str(cls_id))
                            })

            files_data.append({
                "Filename": path_obj.name,
                "Class": main_class,
                "Objects": obj_count,
                "Width": w, 
                "Height": h,
                "Format": fmt,
                "Path": str(path_obj),
                "LabelPath": str(label_file) if label_file else None
            })
            
        except:
            pass
        
        if idx % 50 == 0:
            prog.progress((idx + 1) / len(all_files))
            
    prog.empty()
    
    # Ensure correct columns even if empty
    if not bboxes_data:
        bbox_df = pd.DataFrame(columns=['x', 'y', 'class'])
    else:
        bbox_df = pd.DataFrame(bboxes_data)
        
    return pd.DataFrame(files_data), bbox_df, None, class_map

@st.cache_data
def load_model_results(csv_path):
    """Loads YOLOv9 training results from CSV."""
    if not os.path.exists(csv_path):
        return None
    
    try:
        df = pd.read_csv(csv_path)
        # Clean columns (strip spaces)
        df.columns = df.columns.str.strip()
        return df
    except Exception as e:
        st.error(f"DEBUG: Error loading results.csv: {e}")
        return None

# --- Main UI ---

def main():
    st.title("▲ TriNetra-The Third Eye Dashboard")
    
    # Ticker
    st.markdown("""
    <div style="background: rgba(0, 255, 255, 0.1); padding: 5px; border: 1px solid #0ff; text-align: center; margin-bottom: 20px;">
        <span style="color: #0ff; font-weight: bold; animation: blink 1s infinite;">● SYSTEM ONLINE</span> 
        | SATELLITE UPLINK: <span style="color: #0f0;">ESTABLISHED</span>
        | THREAT LEVEL: <span style="color: #f00;">CRITICAL</span>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar
    st.sidebar.markdown("### /// MISSION BRIEF")
    with st.sidebar.expander("CLASSIFIED INTEL", expanded=True):
        st.markdown("""
        **OP:** HACKATHON_STORM
        
        **OBJECTIVE:** 
        Real-time aerial reconnaissance and threat identification using YOLOv9 neural networks.
        
        **TARGETS:**
        Vehicles, Weaponry, Personnel.
        
        **STATUS:**
        AI Model Deployed. Analysis in progress.
        """)
        
    st.sidebar.markdown("---")
    
    # Deploy Button
    if st.sidebar.button("INITIATE_DEPLOYMENT"):
        with st.sidebar.status("ESTABLISHING_UPLINK...") as status:
            time.sleep(1)
            st.write("Handshake initiated...")
            time.sleep(1)
            st.write("Encrypting feed...")
            time.sleep(1)
            status.update(label="DEPLOYMENT_COMPLETE", state="complete", expanded=False)
        st.sidebar.success("ASSETS_DEPLOYED")

    st.sidebar.markdown("### /// SYSTEM CONFIGURATION")
    
    default_path = r"C:\Users\Dell\OneDrive\Desktop\Dasbora\military_object_dataset (2)\military_object_dataset"
    if not os.path.exists(default_path):
         default_path = os.getcwd()
    
    folder_path = st.sidebar.text_input("DATASET_ROOT", value=default_path)
    
    # Load Image Data
    df, bbox_df, error, class_map = load_data(folder_path)
    
    # Load Model Data
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_path = os.path.join(script_dir, "results.csv")
    model_df = load_model_results(results_path)
    
    # Check for Prediction Images
    predict_path = os.path.join(script_dir, "predict")
    has_predictions = os.path.exists(predict_path) and os.path.isdir(predict_path)
    
    if error:
        st.error(f"SYSTEM ERROR: {error}")
        return

    # --- Header Metrics ---
    st.markdown("---")
    rows = st.columns(4)
    rows[0].metric("TOTAL_ASSETS", len(df))
    rows[1].metric("OBJECTS_DETECTED", len(bbox_df) if bbox_df is not None else 0)
    rows[2].metric("CLASSES_IDENTIFIED", df['Class'].nunique())
    rows[3].metric("AVG_RESOLUTION", f"{int(df['Width'].mean())}x{int(df['Height'].mean())}")
    
    # --- Model Metrics (Home Page Feature) ---
    if model_df is not None and not model_df.empty:
        best_map = model_df['metrics/mAP50-95(B)'].max()
        last_map = model_df['metrics/mAP50-95(B)'].iloc[-1]
        best_epoch = model_df.loc[model_df['metrics/mAP50-95(B)'].idxmax(), 'epoch']
        min_loss = model_df['val/box_loss'].min()
        
        # Additional User Requested Metrics
        best_precision = model_df['metrics/precision(B)'].max()
        current_map50 = model_df['metrics/mAP50(B)'].iloc[-1]
        
        st.markdown("### >> MODEL_INTELLIGENCE_STATUS")
        m_cols = st.columns(6)
        m_cols[0].metric("PRECISION_SCORE", f"{best_precision:.3f}")
        m_cols[1].metric("mAP@0.50", f"{current_map50:.4f}")
        m_cols[2].metric("BEST_mAP_50-95", f"{best_map:.4f}", f"Epoch {int(best_epoch)}")
        m_cols[3].metric("CURRENT_mAP_50-95", f"{last_map:.4f}", f"{last_map - model_df['metrics/mAP50-95(B)'].iloc[-2]:.4f}")
        m_cols[4].metric("MIN_BOX_LOSS", f"{min_loss:.4f}")
        m_cols[5].metric("EPOCHS", int(model_df['epoch'].max()))
        st.markdown("---")
    st.markdown("---")

    # --- Pre-computation ---
    if not df.empty:
        df['Resolution_MP'] = (df['Width'] * df['Height']) / 1_000_000
        df['AspectRatio'] = df['Width'] / df['Height']

    # --- Tabs ---
    tabs = st.tabs(["[1] MODEL_PERFORMANCE", "[2] LIVE_DRONE_FEED", "[3] MISSION_OVERVIEW", "[4] GEOMETRY_INTEL", "[5] IMAGE_QUALITY", "[6] TARGET_HEATMAPS", "[7] VISUAL_RECON"])

    # TAB 1: MODEL PERFORMANCE
    with tabs[0]:
        st.markdown("#### >> MODEL_TRAINING_ANALYTICS")
        
        if model_df is not None:
            # 1. Training & Validation Loss
            st.markdown("##### 1. Loss Trajectories (Training vs Validation)")
            
            loss_cols = st.columns(2)
            with loss_cols[0]:
                fig_box = px.line(model_df, x='epoch', y=['train/box_loss', 'val/box_loss'], 
                                  title="Box Loss", template="plotly_dark",
                                  color_discrete_sequence=['#00bcd4', '#ff4081'])
                fig_box.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', legend_title="Loss Type")
                st.plotly_chart(fig_box, use_container_width=True)
                
            with loss_cols[1]:
                fig_cls = px.line(model_df, x='epoch', y=['train/cls_loss', 'val/cls_loss'], 
                                  title="Class Loss", template="plotly_dark",
                                  color_discrete_sequence=['#00bcd4', '#ff4081'])
                fig_cls.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', legend_title="Loss Type")
                st.plotly_chart(fig_cls, use_container_width=True)
            
            # 2. Key Metrics
            st.markdown("##### 2. Performance Metrics (Precision / Recall / mAP)")
            fig_metrics = px.line(model_df, x='epoch', y=['metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)'],
                                  template="plotly_dark", color_discrete_sequence=px.colors.qualitative.Bold)
            fig_metrics.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', legend_title="Metric")
            st.plotly_chart(fig_metrics, use_container_width=True)
            
        else:
            st.warning(f"TRAINING_DATA_NOT_FOUND: 'results.csv' missing in {results_path}.")
            
        # 3. Prediction Gallery
        st.markdown("---")
        st.markdown("#### >> PREDICTION_VALIDATION_GALLERY")
        
        if has_predictions:
            # List images in predict folder
            pred_images = []
            for f in os.listdir(predict_path):
                if f.lower().endswith(SUPPORTED_FORMATS):
                    pred_images.append(os.path.join(predict_path, f))
            
            if pred_images:
                st.success(f"LOADED {len(pred_images)} PREDICTION ARTIFACTS")
                
                # Simple Gallery
                p_cols = st.columns(4)
                for i, img_p in enumerate(pred_images[:20]): # Limit to first 20 for preview
                    with p_cols[i % 4]:
                        st.image(img_p, caption=os.path.basename(img_p), use_container_width=True)
                
                if len(pred_images) > 20:
                    st.info(f"...and {len(pred_images) - 20} more artifacts (Display limited for performance)")
            else:
                st.warning("PREDICTION_FOLDER_EMPTY: No images found in 'predict/'")
        else:
            st.error("MISSING_ARTIFACT: 'predict' folder not found.")
            st.info("ACTION_REQUIRED: Please extract 'predict.rar' into a folder named 'predict' in the project root to view prediction visualizations.")

    # TAB 2: LIVE DRONE FEED
    with tabs[1]:
        st.markdown("#### >> REAL_TIME_AERIAL_FEED")
        
        if has_predictions and has_predictions: # Checking again just to be safe
             # List images in predict folder
            pred_images_live = []
            for f in os.listdir(predict_path):
                 if f.lower().endswith(SUPPORTED_FORMATS):
                    pred_images_live.append(os.path.join(predict_path, f))
            
            if pred_images_live:
                c1, c2 = st.columns([3, 1])
                with c1:
                    live_placeholder = st.empty()
                    
                    # Simulation Mode Toggle
                    is_live = st.toggle("ACTIVATE_LIVE_FEED", value=False)
                    
                    if is_live:
                        # Loop through a few images to simulate video
                        for _ in range(3): # Loop 3 times to show effect then stop to save resources
                            for img_p in pred_images_live[:10]: # Cycle first 10 images
                                with live_placeholder.container():
                                    # Load and add overlay
                                    pil_img = Image.open(img_p).convert("RGBA")
                                    # Add a red "REC" dot and crosshair
                                    d = ImageDraw.Draw(pil_img)
                                    w, h = pil_img.size
                                    d.text((20, 20), "● REC", fill="red", font=ImageFont.load_default())
                                    d.line([(w/2 - 20, h/2), (w/2 + 20, h/2)], fill="red", width=2)
                                    d.line([(w/2, h/2 - 20), (w/2, h/2 + 20)], fill="red", width=2)
                                    
                                    st.image(pil_img, use_container_width=True, caption=f"LIVE_FEED // {os.path.basename(img_p)}")
                                time.sleep(0.5)
                        st.success("SEQUENCE_COMPLETE")
                    else:
                         with live_placeholder.container():
                            st.info("FEED_OFFLINE. TOGGLE SWITCH TO ACTIVATE.")
                            st.image(Image.new('RGB', (640, 480), color=(10, 10, 20)), caption="NO SIGNAL")

                with c2:
                    st.markdown("##### TELEMETRY")
                    st.metric("ALTITUDE", "1500 ft", delta="Stable")
                    st.metric("SPEED", "45 knots", delta="-2")
                    st.metric("BATTERY", "84%", delta="-1%")
                    st.markdown("---")
                    st.write("TARGET_LOCK: **DISABLED**")
                    st.write("ENCRYPTION: **AES-256**")

            else:
                st.warning("NO_IMAGES_FOR_FEED")
        else:
             st.error("FEED_UNAVAILABLE: CONNECT_DRONE (Extract 'predict' folder)")

    # TAB 3: MISSION OVERVIEW (3 Charts)
    with tabs[2]:
        st.markdown("#### >> MISSION_OVERVIEW")
        c1, c2 = st.columns([2, 1])
        with c1:
            st.markdown("##### 1. Target Class Distribution (Bar)")
            # Chart 1: Bar
            counts = bbox_df['class'].value_counts().reset_index() if bbox_df is not None else pd.DataFrame(columns=['class', 'count'])
            counts.columns = ['class', 'count']
            fig_bar = px.bar(counts, x='class', y='count', color='count', 
                         color_continuous_scale='Teal', template="plotly_dark")
            fig_bar.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(family="Courier New", color="#0ff"))
            st.plotly_chart(fig_bar, use_container_width=True)
            
        with c2:
            st.markdown("##### 2. Asset Format Composition (Pie)")
            # Chart 2: Pie
            fig_pie = px.pie(df, names='Format', template="plotly_dark", 
                             color_discrete_sequence=px.colors.sequential.Teal,
                             hole=0.5)
            fig_pie.update_layout(paper_bgcolor='rgba(0,0,0,0)', font=dict(family="Courier New", color="#0ff"), showlegend=False)
            st.plotly_chart(fig_pie, use_container_width=True)
            
        st.markdown("##### 3. Hierarchy Treemap (Class Volume)")
        # Chart 3: Treemap
        if not counts.empty:
            fig_tree = px.treemap(counts, path=['class'], values='count', 
                                  color='count', color_continuous_scale='Teal', template="plotly_dark")
            fig_tree.update_layout(paper_bgcolor='rgba(0,0,0,0)', font=dict(family="Courier New", color="#0ff"))
            st.plotly_chart(fig_tree, use_container_width=True)

    # TAB 4: GEOMETRY (3 Charts)
    with tabs[3]:
        st.markdown("#### >> GEOMETRIC_INTELLIGENCE")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### 4. Resolution Scatter (Width vs Height)")
            # Chart 4: Scatter
            fig_scat = px.scatter(df, x='Width', y='Height', color='Class', 
                                  template="plotly_dark", opacity=0.7)
            fig_scat.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_scat, use_container_width=True)
            
        with c2:
            st.markdown("##### 5. Aspect Ratio Distribution")
            # Chart 5: Histogram AR
            fig_ar = px.histogram(df, x='AspectRatio', nbins=30, template="plotly_dark",
                                  color_discrete_sequence=['#00bcd4'])
            fig_ar.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_ar, use_container_width=True)
            
        st.markdown("##### 6. Class vs Aspect Ratio (Morphology)")
        # Chart 6: Box Plot
        fig_box = px.box(df, x='Class', y='AspectRatio', color='Class', template="plotly_dark")
        fig_box.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

    # TAB 5: QUALITY (3 Charts)
    with tabs[4]:
        st.markdown("#### >> SIGNAL_QUALITY_ANALYSIS")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### 7. Image Resolution (Megapixels)")
            # Chart 7: Histogram MP
            fig_mp = px.histogram(df, x='Resolution_MP', nbins=20, template="plotly_dark",
                                  color_discrete_sequence=['#00bcd4'], title="Megapixel Distribution")
            fig_mp.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_mp, use_container_width=True)
            
        with c2:
            st.markdown("##### 8. Object Density (Targets per Frame)")
            # Chart 8: Histogram Objects
            fig_obj = px.histogram(df, x='Objects', nbins=15, template="plotly_dark",
                                   color_discrete_sequence=['#00bcd4'])
            fig_obj.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_obj, use_container_width=True)
            
        st.markdown("##### 9. Resolution Variability by Class")
        # Chart 9: Box MP
        fig_box_mp = px.box(df, x='Class', y='Resolution_MP', color='Class', template="plotly_dark")
        fig_box_mp.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', showlegend=False)
        st.plotly_chart(fig_box_mp, use_container_width=True)

    # TAB 6: HEATMAPS (2 Charts)
    with tabs[5]:
        st.markdown("#### >> SPATIAL_AND_CORRELATION_INTEL")
        
        c1, c2 = st.columns(2) 
        with c1:
            st.markdown("##### 10. Global Object Density Heatmap")
            # Chart 10: Density Heatmap
            if bbox_df is not None and not bbox_df.empty:
                fig_heat = px.density_heatmap(bbox_df, x='x', y='y', nbinsx=30, nbinsy=30, 
                                              color_continuous_scale='Electric', template="plotly_dark")
                fig_heat.add_shape(type="rect", x0=0, y0=0, x1=1, y1=1, line=dict(color="Cyan", width=3))
                fig_heat.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    xaxis=dict(range=[0, 1], title="X (Norm)"), yaxis=dict(range=[1, 0], title="Y (Norm)"),
                )
                st.plotly_chart(fig_heat, use_container_width=True)
            else:
                st.warning("No BBox Data")
                
        with c2:
            st.markdown("##### 11. Class-Format Correlation Matrix")
            # Chart 11: Correlation Heatmap
            if not df.empty:
                cross = pd.crosstab(df['Class'], df['Format'])
                fig_corr = px.imshow(cross, text_auto=True, color_continuous_scale='Teal', template="plotly_dark")
                fig_corr.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig_corr, use_container_width=True)

    # TAB 7: VISUAL RECON
    with tabs[6]:
        st.markdown("#### >> VISUAL_RECONNAISSANCE_FEED")
        
        f1, f2 = st.columns([3, 1])
        with f1:
            searched_classes = st.multiselect("FILTER_BY_Suspected_Class", options=["All"] + sorted(list(df['Class'].unique())))
        with f2:
            show_bboxes = st.toggle("OVERLAY_BOUNDING_BOXES", value=True)
            
        gallery_df = df
        if searched_classes and "All" not in searched_classes:
            gallery_df = df[df['Class'].isin(searched_classes)]
            
        # Pagination
        items_per_page = 8
        if len(gallery_df) > 0:
            pages = max(1, (len(gallery_df)-1)//items_per_page + 1)
            curr_page = st.number_input("PAGE_SELECTOR", min_value=1, max_value=pages, step=1)
            
            start = (curr_page - 1) * items_per_page
            batch = gallery_df.iloc[start : start+items_per_page]
            
            cols = st.columns(4)
            for i, (_, row) in enumerate(batch.iterrows()):
                c = cols[i % 4]
                img_path = row['Path']
                lbl_path = row['LabelPath']
                
                with c:
                    if show_bboxes and lbl_path:
                        img_display = draw_bboxes(img_path, lbl_path, class_map)
                    else:
                        img_display = Image.open(img_path)
                        
                    if img_display:
                        st.image(img_display, caption=f"ID: {row['Filename']} | CLS: {row['Class']}", use_container_width=True)
                    else:
                        st.error("IMG_CORRUPTED")
        else:
            st.info("NO_INTEL_MATCHING_CRITERIA")

if __name__ == "__main__":
    main()
