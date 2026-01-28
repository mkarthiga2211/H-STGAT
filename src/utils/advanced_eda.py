import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
import json
from pathlib import Path

# Set visual aesthetics
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['axes.titlesize'] = 16

# Base directory setup relative to script location (src/utils/)
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_RAW = BASE_DIR / "data" / "raw"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

def analyze_electrical_grid():
    print("--- 1. Analyzing Electrical Grid (IEEE 118-Bus) ---")
    # Generating mock IEEE 118-Bus data
    G = nx.generators.random_graphs.powerlaw_cluster_graph(118, 2, 0.1, seed=42)
    pos = nx.spring_layout(G, seed=42)

    # 1.1 Force-Directed Network Graph (Plotly)
    edge_x = []
    edge_y = []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y, line=dict(width=0.5, color='#888'),
        hoverinfo='none', mode='lines')

    node_x = [pos[node][0] for node in G.nodes()]
    node_y = [pos[node][1] for node in G.nodes()]

    node_trace = go.Scatter(
        x=node_x, y=node_y, mode='markers', hoverinfo='text',
        marker=dict(
            showscale=True, 
            colorscale='Viridis', 
            size=10,
            colorbar=dict(
                thickness=15, 
                title=dict(text='Connectivity', side='right'), 
                xanchor='left'
            )
        )
    )

    node_adjacencies = []
    node_text = []
    for node, adjacencies in enumerate(G.adjacency()):
        node_adjacencies.append(len(adjacencies[1]))
        node_text.append(f'Bus ID: {node}<br># of connections: {len(adjacencies[1])}')

    node_trace.marker.color = node_adjacencies
    node_trace.text = node_text

    fig1 = go.Figure(data=[edge_trace, node_trace],
                 layout=go.Layout(title='Interactive IEEE 118-Bus System Topology',
                 showlegend=False, hovermode='closest', margin=dict(b=20,l=5,r=5,t=40)))
    
    # Save plotly figure
    grid_html = REPORTS_DIR / "grid_topology.html"
    fig1.write_html(str(grid_html))
    print(f"Interactive Grid Topology saved to: {grid_html}")

    # 1.2 Adjacency Matrix Heatmap
    adj_matrix = nx.to_numpy_array(G)
    plt.figure(figsize=(10, 8))
    sns.heatmap(adj_matrix, cmap="Blues", cbar=False)
    plt.title("Grid Adjacency Matrix: Connectivity Density")
    plt.xlabel("Bus ID")
    plt.ylabel("Bus ID")
    plt.savefig(REPORTS_DIR / "grid_adjacency.png")
    plt.close()

    # 1.3 Node Degree Distribution
    degrees = [G.degree(n) for n in G.nodes()]
    plt.figure(figsize=(8, 6))
    sns.histplot(degrees, kde=True, bins=15, color='salmon')
    plt.title("Node Degree Distribution (Scale-Free Property Check)")
    plt.xlabel("Degree (Number of Connections)")
    plt.savefig(REPORTS_DIR / "grid_degree_dist.png")
    plt.close()
    print("Grid plots saved to reports folder.")

def analyze_satellite_data():
    print("--- 2. Analyzing Satellite Imagery (Sentinel-2) ---")
    SYNTHETIC_PATH = DATA_RAW / "sentinel_synthetic"
    if SYNTHETIC_PATH.exists():
        sample_files = list(SYNTHETIC_PATH.glob("*.npy"))
        if sample_files:
            sample_file = sample_files[0]
            with open(SYNTHETIC_PATH / "metadata.json", "r") as f:
                meta_data = json.load(f)
            df_meta = pd.DataFrame(meta_data)
            bands_data = np.load(sample_file)
            
            # 2.1 Spectral Band Histogram
            band_indices = {'Blue': 0, 'Green': 1, 'Red': 2, 'NIR': 7}
            fig, axes = plt.subplots(1, 4, figsize=(20, 5))
            for i, (name, idx) in enumerate(band_indices.items()):
                sns.histplot(bands_data[idx].flatten(), bins=50, ax=axes[i], color='teal')
                axes[i].set_title(f"{name} Band Distribution")
            plt.tight_layout()
            plt.savefig(REPORTS_DIR / "sentinel_histograms.png")
            plt.close()

            # 2.2 Cloud Cover Distribution
            plt.figure(figsize=(8, 6))
            sns.violinplot(data=df_meta, y='cloud_cover', color='skyblue', inner="quart")
            plt.title("Sentinel-2 Cloud Cover Distribution")
            plt.savefig(REPORTS_DIR / "sentinel_cloud_violin.png")
            plt.close()

            # 2.3 NDVI Heatmap
            red = bands_data[2].astype(float)
            nir = bands_data[7].astype(float)
            ndvi = (nir - red) / (nir + red + 1e-10)
            
            plt.figure(figsize=(10, 8))
            plt.imshow(ndvi, cmap='RdYlGn')
            plt.colorbar(label='NDVI Value')
            plt.title("NDVI Heatmap (Vegetation Detection)")
            plt.savefig(REPORTS_DIR / "sentinel_ndvi.png")
            plt.close()
            print("Satellite analysis plots saved to reports folder.")
    else:
        print("Sentinel synthetic data not found. Run synthetic_data_gen.py first.")

def analyze_power_plants():
    print("--- 3. Analyzing Global Power Plants ---")
    data_size = 500
    countries = ['USA', 'China', 'India', 'Brazil', 'Germany', 'Japan']
    fuels = ['Coal', 'Hydro', 'Solar', 'Wind', 'Gas', 'Nuclear']

    df_power = pd.DataFrame({
        'country': np.random.choice(countries, data_size),
        'primary_fuel': np.random.choice(fuels, data_size),
        'capacity_mw': np.random.lognormal(mean=5, sigma=1.5, size=data_size),
        'commissioning_year': np.random.randint(1950, 2024, size=data_size),
        'latitude': np.random.uniform(-60, 80, size=data_size),
        'longitude': np.random.uniform(-160, 160, size=data_size)
    })

    # 3.1 Geospatial Map (Interactive)
    # Using simple scatter for local script if Mapbox Token is missing/not needed
    fig_map = px.scatter_geo(df_power, lat="latitude", lon="longitude", 
                             color="primary_fuel", size="capacity_mw",
                             hover_name="country", title="Power Plant Distribution")
    fig_map.write_html(str(REPORTS_DIR / "power_plant_map.html"))

    # 3.2 Sunburst Chart
    fig_sun = px.sunburst(df_power, path=['country', 'primary_fuel'], values='capacity_mw',
                      title="Energy Mix Hierarchy")
    fig_sun.write_html(str(REPORTS_DIR / "energy_mix_sunburst.html"))

    # 3.3 Trends
    plt.figure(figsize=(12, 7))
    sns.regplot(data=df_power, x='commissioning_year', y='capacity_mw', 
                scatter_kws={'alpha':0.4, 's': df_power['capacity_mw']/10}, line_kws={'color':'red'})
    plt.yscale('log')
    plt.title("Plant Capacity Trends Over Time")
    plt.ylabel("Capacity (MW)")
    plt.savefig(REPORTS_DIR / "power_trends.png")
    plt.close()
    print("Power plant reports and interactives saved to reports folder.")

if __name__ == "__main__":
    analyze_electrical_grid()
    analyze_satellite_data()
    analyze_power_plants()
    print(f"\nEDA Complete. All results are available in: {REPORTS_DIR}")
