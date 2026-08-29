import os
import argparse
import collections.abc
import numpy as np
import anndata
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import copy

def process_and_reduce_anndata_file(file_name, base_path='data/', reduction_target_percentage=0.05, num_grid_bins=30, num_highlighted_regions=50, expansion_factor=1.2, num_iterations=10):
    """
    Loads an AnnData file, processes cell types for cancer status, performs regional
    cancer cell reduction, saves the reduced AnnData, and visualizes the results.

    Args:
        file_name (str): The name of the .h5ad file (e.g., 'lung9_rep2.h5ad').
        base_path (str): The base directory where the .h5ad files are located.
        reduction_target_percentage (float): Target percentage of cancer cells relative to total original cells.
        num_grid_bins (int): Number of bins for the grid in each dimension (e.g., 30 for 30x30).
        num_highlighted_regions (int): Number of top high-density cancer regions to highlight.
        expansion_factor (float): Factor to expand the size of the highlighted ellipses.
        num_iterations (int): The number of times to repeat the reduction and saving process.
    """

    # Ensure base_path ends with separator
    if not base_path.endswith(('/', '\\')):
        base_path += '/'

    def _clean_structure_recursive(obj, path=""):
        if isinstance(obj, collections.abc.MutableMapping):
            keys_to_rename = {} # Store k_old: k_new
            for k, v in obj.items():
                if isinstance(k, str) and '/' in k:
                    new_k = k.replace('/', '_')
                    print(f"Warning: Renaming problematic key '{k}' to '{new_k}' from AnnData metadata (path: {path}) to avoid H5AD saving error.")
                    keys_to_rename[k] = new_k
                # Recursively clean the value
                cleaned_value = _clean_structure_recursive(v, path=f"{path}/{k}" if path else k)
                if cleaned_value is not v: # Only update if the value changed to a new object
                    obj[k] = cleaned_value
            # Apply renaming after iterating to avoid modifying dict during iteration
            for k_old, k_new in keys_to_rename.items():
                obj[k_new] = obj.pop(k_old) 
            return obj 
        elif isinstance(obj, list):
            new_list = []
            modified = False
            for i, item in enumerate(obj):
                cleaned_item = _clean_structure_recursive(item, path=f"{path}[{i}]")
                if cleaned_item is not item: 
                    modified = True
                new_list.append(cleaned_item)
            return new_list if modified else obj 
        return obj

    def _clean_dataframe_labels(df, df_name):
        if not isinstance(df, pd.DataFrame):
            return False

        modified_any = False

        # Clean columns
        new_columns = []
        modified_cols = False
        for col in df.columns:
            if isinstance(col, str) and '/' in col:
                new_col = col.replace('/', '_')
                print(f"Warning: Renaming problematic column '{col}' to '{new_col}' in {df_name} to avoid H5AD saving error.")
                new_columns.append(new_col)
                modified_cols = True
            else:
                new_columns.append(col)
        if modified_cols:
            df.columns = new_columns
            modified_any = True

        # Clean index
        new_index = []
        modified_idx = False
        for idx_label in df.index:
            if isinstance(idx_label, str) and '/' in idx_label:
                new_idx_label = idx_label.replace('/', '_')
                print(f"Warning: Renaming problematic index label '{idx_label}' to '{new_idx_label}' in {df_name} to avoid H5AD saving error.")
                new_index.append(new_idx_label)
                modified_idx = True
            else:
                new_index.append(idx_label)
        if modified_idx:
            df.index = new_index
            modified_any = True

        if df.index.name is not None and isinstance(df.index.name, str) and '/' in df.index.name:
            new_index_name = df.index.name.replace('/', '_')
            print(f"Warning: Renaming problematic index name '{df.index.name}' to '{new_index_name}' in {df_name} to avoid H5AD saving error.")
            df.index.name = new_index_name
            modified_any = True

        return modified_any

    for i in range(1, num_iterations + 1):
        print(f"\n--- Processing file: {file_name} (Iteration {i}/{num_iterations}) ---")
        full_file_path = os.path.join(base_path, file_name)

        try:
            adata = anndata.read_h5ad(full_file_path)
            print(f"File {file_name} loaded successfully for iteration {i}. Dimensions: {adata.n_obs} x {adata.n_vars}")

            is_breast_cancer_file = ('breast' in file_name.lower())
            is_rectum_thymus_file = ('rectum' in file_name.lower() or 'tuyến ức' in file_name.lower() or 'thymus' in file_name.lower() or 'utdtt' in file_name.lower())

            if 'cell_type' in adata.obs.columns:
                if is_breast_cancer_file:
                    adata.obs['cancer_status'] = adata.obs['cell_type'].apply(lambda x: 'cancer' if x in ['Epithelial', 'EMT'] else 'normal')
                elif is_rectum_thymus_file:
                    adata.obs['cancer_status'] = adata.obs['cell_type'].apply(lambda x: 'cancer' if x == 'malignant cell' else 'normal')
                else:
                    adata.obs['cancer_status'] = adata.obs['cell_type'].apply(lambda x: 'cancer' if x == 'tumor' else 'normal')
            elif 'cell type' in adata.obs.columns:
                if is_breast_cancer_file:
                    adata.obs['cancer_status'] = adata.obs['cell type'].apply(lambda x: 'cancer' if x in ['Epithelial', 'EMT'] else 'normal')
                elif is_rectum_thymus_file:
                    adata.obs['cancer_status'] = adata.obs['cell type'].apply(lambda x: 'cancer' if x == 'malignant cell' else 'normal')
                else:
                    adata.obs['cancer_status'] = adata.obs['cell type'].apply(lambda x: 'cancer' if x == 'tumor' else 'normal')
            else:
                print(f"Warning: No 'cell_type' or 'cell type' column found in adata.obs of {file_name}. Skipping.")
                continue

            if 'spatial' in adata.obsm.keys():
                spatial_coords = adata.obsm['spatial']
            else:
                print(f"Warning: No 'spatial' key found in adata.obsm of {file_name}. Skipping.")
                continue 

            plot_df_original = pd.DataFrame({
                'spatial_x': spatial_coords[:, 0],
                'spatial_y': spatial_coords[:, 1],
                'cancer_status': adata.obs['cancer_status'].values
            })

            normal_cells_df = plot_df_original[plot_df_original['cancer_status'] == 'normal']
            cancer_cells_df = plot_df_original[plot_df_original['cancer_status'] == 'cancer']

            print(f"Original cell counts for iteration {i}: Total = {len(plot_df_original)}, Cancer = {len(cancer_cells_df)}")

            total_original_cells = len(plot_df_original)
            target_cancer_cells_count = int(total_original_cells * reduction_target_percentage)

            if len(cancer_cells_df) <= target_cancer_cells_count:
                print(f"Current cancer cell count ({len(cancer_cells_df)}) is already below or equal to {reduction_target_percentage*100}% of total cells. No reduction needed.")
                reduced_plot_df = plot_df_original.copy()
                adata_reduced = adata.copy()
                bin_counts_sorted = pd.DataFrame() 
                overall_x_min, overall_x_max = plot_df_original['spatial_x'].min(), plot_df_original['spatial_x'].max()
                overall_y_min, overall_y_max = plot_df_original['spatial_y'].min(), plot_df_original['spatial_y'].max()
                x_edges = np.linspace(overall_x_min, overall_x_max, num_grid_bins + 1)
                y_edges = np.linspace(overall_y_min, overall_y_max, num_grid_bins + 1)
            else:
                num_to_remove = len(cancer_cells_df) - target_cancer_cells_count
                print(f"Need to remove {num_to_remove} cancer cells to reach target {reduction_target_percentage*100}% for iteration {i}.")

                overall_x_min, overall_x_max = plot_df_original['spatial_x'].min(), plot_df_original['spatial_x'].max()
                overall_y_min, overall_y_max = plot_df_original['spatial_y'].min(), plot_df_original['spatial_y'].max()

                x_edges = np.linspace(overall_x_min, overall_x_max, num_grid_bins + 1)
                y_edges = np.linspace(overall_y_min, overall_y_max, num_grid_bins + 1)

                cancer_cells_df_with_grid = cancer_cells_df.copy()
                cancer_cells_df_with_grid['x_bin'] = pd.cut(cancer_cells_df_with_grid['spatial_x'], bins=x_edges, labels=False, include_lowest=True)
                cancer_cells_df_with_grid['y_bin'] = pd.cut(cancer_cells_df_with_grid['spatial_y'], bins=y_edges, labels=False, include_lowest=True)
                cancer_cells_df_with_grid[['x_bin', 'y_bin']] = cancer_cells_df_with_grid[['x_bin', 'y_bin']].fillna(-1).astype(int)

                bin_counts = cancer_cells_df_with_grid.groupby(['x_bin', 'y_bin']).size().reset_index(name='count')
                bin_counts_sorted = bin_counts.sort_values(by='count', ascending=False)

                removed_indices = []
                current_removed_count = 0

                for _, row in bin_counts_sorted.iterrows():
                    if current_removed_count >= num_to_remove:
                        break

                    x_bin, y_bin = row['x_bin'], row['y_bin']

                    cells_in_current_bin_indices = cancer_cells_df_with_grid[
                        (cancer_cells_df_with_grid['x_bin'] == x_bin) &
                        (cancer_cells_df_with_grid['y_bin'] == y_bin)
                    ].index

                    can_remove_from_this_bin = min(len(cells_in_current_bin_indices), num_to_remove - current_removed_count)

                    if can_remove_from_this_bin > 0:
                        selected_for_removal = np.random.choice(cells_in_current_bin_indices.to_numpy(), size=can_remove_from_this_bin, replace=False)
                        removed_indices.extend(selected_for_removal.tolist())
                        current_removed_count += can_remove_from_this_bin

                final_cancer_cells_df = cancer_cells_df.drop(removed_indices)
                reduced_plot_df = pd.concat([normal_cells_df, final_cancer_cells_df])

                print(f"Cancer cells after reduction for iteration {i}: {len(final_cancer_cells_df)} (approx. {len(final_cancer_cells_df) / total_original_cells * 100:.2f}% of total original cells)")

                # --- Save Reduced AnnData object --- #
                indices_to_keep = reduced_plot_df.index
                adata_reduced = adata[indices_to_keep].copy()
                adata_reduced.obs['cancer_status'] = reduced_plot_df['cancer_status'].loc[indices_to_keep]

                print("Attempting to clean AnnData object keys for '" + file_name + "' (Iteration " + str(i) + ") before saving...")
                adata_reduced.uns = _clean_structure_recursive(adata_reduced.uns, path="adata_reduced.uns")
                _clean_dataframe_labels(adata_reduced.obs, "adata_reduced.obs")
                _clean_dataframe_labels(adata_reduced.var, "adata_reduced.var")

                for attr_name in ['obsm', 'varm', 'obsp', 'varp']:
                    attr_obj = getattr(adata_reduced, attr_name)
                    if attr_obj is not None:
                        keys_to_rename_top = {}
                        for k in list(attr_obj.keys()):
                            if isinstance(k, str) and '/' in k:
                                new_k = k.replace('/', '_')
                                keys_to_rename_top[k] = new_k
                            value = attr_obj[k]
                            cleaned_value = _clean_structure_recursive(value, path=f"adata_reduced.{attr_name}/{k}")
                            if cleaned_value is not value:
                                attr_obj[k] = cleaned_value
                        for k_old, k_new in keys_to_rename_top.items():
                            if k_old in attr_obj:
                                attr_obj[k_new] = attr_obj.pop(k_old)

                if hasattr(adata_reduced, 'layers') and adata_reduced.layers is not None:
                    keys_to_rename_layers = {}
                    for k in list(adata_reduced.layers.keys()):
                        if isinstance(k, str) and '/' in k:
                            new_k = k.replace('/', '_')
                            keys_to_rename_layers[k] = new_k
                    for k_old, k_new in keys_to_rename_layers.items():
                        if k_old in adata_reduced.layers:
                            adata_reduced.layers[k_new] = adata_reduced.layers.pop(k_old)

                if adata_reduced.raw is not None:
                    print(f"Attempting to clean adata.raw attributes for '{file_name}' (Iteration {i})...")
                    _clean_dataframe_labels(adata_reduced.raw.var, "adata_reduced.raw.var")
                    _clean_dataframe_labels(adata_reduced.raw.obs, "adata_reduced.raw.obs")
                    adata_reduced.raw.uns = _clean_structure_recursive(adata_reduced.raw.uns, path="adata_reduced.raw.uns")

                    if hasattr(adata_reduced.raw, 'layers') and adata_reduced.raw.layers is not None:
                        keys_to_rename_raw_layers = {}
                        for k in list(adata_reduced.raw.layers.keys()):
                            if isinstance(k, str) and '/' in k:
                                new_k = k.replace('/', '_')
                                keys_to_rename_raw_layers[k] = new_k
                        for k_old, k_new in keys_to_rename_raw_layers.items():
                            if k_old in adata_reduced.raw.layers:
                                adata_reduced.layers[k_new] = adata_reduced.layers.pop(k_old)

                    for raw_attr_name in ['obsm', 'varm', 'obsp', 'varp']:
                        raw_attr_obj = getattr(adata_reduced.raw, raw_attr_name)
                        if raw_attr_obj is not None:
                            keys_to_rename_top = {} 
                            for k in list(raw_attr_obj.keys()):
                                if isinstance(k, str) and '/' in k:
                                    new_k = k.replace('/', '_')
                                    keys_to_rename_top[k] = new_k
                                value = raw_attr_obj[k]
                                cleaned_value = _clean_structure_recursive(value, path=f"adata_reduced.raw.{raw_attr_name}/{k}")
                                if cleaned_value is not value:
                                    raw_attr_obj[k] = cleaned_value
                            for k_old, k_new in keys_to_rename_top.items():
                                if k_old in raw_attr_obj:
                                    raw_attr_obj[k_new] = raw_attr_obj.pop(k_old)

                output_file_name_iter = f"processed_{i}_{file_name.replace('.h5ad', '_post_po.h5ad')}"
                output_full_path_iter = os.path.join(base_path, output_file_name_iter)
                adata_reduced.write(output_full_path_iter)
                print(f"Reduced AnnData object for iteration {i} saved to: {output_full_path_iter}")
                print(f"Number of cells in new file for iteration {i}: {adata_reduced.n_obs}")

            # Visualization
            plt.figure(figsize=(12, 10))
            sns.scatterplot(
                data=plot_df_original,
                x='spatial_x',
                y='spatial_y',
                hue='cancer_status',
                s=5,
                alpha=0.7,
                palette={'normal': 'blue', 'cancer': 'red'}
            )

            plt.xlabel('Spatial X-coordinate', fontsize=24)
            plt.ylabel('Spatial Y-coordinate', fontsize=24)
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.legend(title='Cell Status', fontsize=18, title_fontsize=20, markerscale=3.0)
            plt.gca().set_aspect('equal', adjustable='box')

            if not bin_counts_sorted.empty:
                import matplotlib.patches as patches
                ax = plt.gca()
                for _, row in bin_counts_sorted.head(num_highlighted_regions).iterrows():
                    x_bin_idx = int(row['x_bin'])
                    y_bin_idx = int(row['y_bin'])
                    x_start = x_edges[x_bin_idx]
                    x_end = x_edges[x_bin_idx + 1]
                    y_start = y_edges[y_bin_idx]
                    y_end = y_edges[y_bin_idx + 1]

                    x_center = (x_start + x_end) / 2
                    y_center = (y_start + y_end) / 2
                    width = (x_end - x_start) * expansion_factor
                    height = (y_end - y_start) * expansion_factor

                    ellipse = patches.Ellipse(
                        (x_center, y_center),
                        width,
                        height,
                        angle=0, 
                        linewidth=2,
                        edgecolor='green',
                        facecolor='none',
                        linestyle='--', alpha=0.8
                    )
                    ax.add_patch(ellipse)
            
            output_img_orig = os.path.join(base_path, f"vis_orig_iter{i}_{file_name.replace('.h5ad', '.png')}")
            plt.savefig(output_img_orig)
            plt.close()

            plt.figure(figsize=(10, 8))
            sns.scatterplot(
                data=reduced_plot_df,
                x='spatial_x',
                y='spatial_y',
                hue='cancer_status',
                s=5,
                alpha=0.7,
                palette={'normal': 'blue', 'cancer': 'red'}
            )

            for x_edge in x_edges:
                plt.axvline(x=x_edge, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
            for y_edge in y_edges:
                plt.axhline(y=y_edge, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)

            plt.xlabel('Spatial X-coordinate', fontsize=24)
            plt.ylabel('Spatial Y-coordinate', fontsize=24)
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.legend(title='Cell Status', fontsize=18, title_fontsize=20, markerscale=3.0, loc='lower left')
            plt.gca().set_aspect('equal', adjustable='box')
            
            output_img_reduced = os.path.join(base_path, f"vis_reduced_iter{i}_{file_name.replace('.h5ad', '.png')}")
            plt.savefig(output_img_reduced)
            plt.close()
            
            print(f"Saved visualizations to {base_path}")

        except Exception as e:
            print(f"An error occurred during iteration {i} while processing file {file_name}: {e}")

def main():
    parser = argparse.ArgumentParser(description="Reduce cancer cell proportion and visualize.")
    parser.add_argument("--file_name", type=str, required=True, help="Name of the .h5ad file")
    parser.add_argument("--base_path", type=str, default="data/", help="Base path to data folder")
    parser.add_argument("--reduction_target", type=float, default=0.05, help="Target cancer cell percentage (e.g., 0.05 for 5%)")
    parser.add_argument("--grid_bins", type=int, default=30, help="Number of bins for spatial grid")
    parser.add_argument("--highlighted_regions", type=int, default=50, help="Number of dense regions to highlight")
    parser.add_argument("--expansion_factor", type=float, default=1.2, help="Factor to expand drawn ellipses")
    parser.add_argument("--iterations", type=int, default=10, help="Number of reduction iterations to perform")
    
    args = parser.parse_args()
    
    process_and_reduce_anndata_file(
        file_name=args.file_name,
        base_path=args.base_path,
        reduction_target_percentage=args.reduction_target,
        num_grid_bins=args.grid_bins,
        num_highlighted_regions=args.highlighted_regions,
        expansion_factor=args.expansion_factor,
        num_iterations=args.iterations
    )

if __name__ == "__main__":
    main()
