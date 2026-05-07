import pickle
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

# =====================================================
# PKL FILE PATH
# =====================================================

pkl_file = r"C:\Users\azizu\OneDrive\Desktop\IMDB Dataset\best_model.pkl"

# =====================================================
# LOAD PKL FILE
# =====================================================

with open(pkl_file, "rb") as f:

    data = pickle.load(f)

# =====================================================
# CREATE OUTPUT FOLDER
# =====================================================

output_folder = "csv_output"

os.makedirs(output_folder, exist_ok=True)

# =====================================================
# PROCESS DICTIONARY
# =====================================================

if isinstance(data, dict):

    print("\nDictionary Keys:\n")

    for key, value in data.items():

        print(f"Processing: {key}")

        # =================================================
        # NUMPY ARRAY
        # =================================================

        if isinstance(value, np.ndarray):

            arr = value

            print("Shape:", arr.shape)

            # ---------------------------------------------
            # RESHAPE ARRAYS
            # ---------------------------------------------

            if arr.ndim == 1:

                arr = arr.reshape(-1, 1)

            elif arr.ndim > 2:

                arr = arr.reshape(arr.shape[0], -1)

            # ---------------------------------------------
            # SAVE CSV
            # ---------------------------------------------

            df = pd.DataFrame(arr)

            csv_path = os.path.join(
                output_folder,
                f"{key}.csv"
            )

            df.to_csv(csv_path, index=False)

            print(f"CSV Saved: {csv_path}")

            # ---------------------------------------------
            # CREATE GRAPH
            # ---------------------------------------------

            try:

                plt.figure(figsize=(10, 5))

                # PLOT FIRST COLUMN
                plt.plot(df.iloc[:, 0])

                plt.title(f"{key} Graph")

                plt.xlabel("Index")

                plt.ylabel("Value")

                graph_path = os.path.join(
                    output_folder,
                    f"{key}_graph.png"
                )

                plt.savefig(graph_path)

                plt.close()

                print(f"Graph Saved: {graph_path}")

            except Exception as e:

                print("Graph Error:", e)

        # =================================================
        # LIST
        # =================================================

        elif isinstance(value, list):

            try:

                df = pd.DataFrame(value)

                csv_path = os.path.join(
                    output_folder,
                    f"{key}.csv"
                )

                df.to_csv(csv_path, index=False)

                print(f"CSV Saved: {csv_path}")

                # GRAPH
                plt.figure(figsize=(10, 5))

                plt.plot(df.iloc[:, 0])

                plt.title(f"{key} Graph")

                plt.xlabel("Index")

                plt.ylabel("Value")

                graph_path = os.path.join(
                    output_folder,
                    f"{key}_graph.png"
                )

                plt.savefig(graph_path)

                plt.close()

                print(f"Graph Saved: {graph_path}")

            except Exception as e:

                print(f"Cannot process list: {key}")
                print(e)

        else:

            print(f"Skipped unsupported type: {key}")

        print("-" * 50)

# =====================================================
# IF MAIN OBJECT IS ARRAY
# =====================================================

elif isinstance(data, np.ndarray):

    arr = data

    if arr.ndim == 1:

        arr = arr.reshape(-1, 1)

    elif arr.ndim > 2:

        arr = arr.reshape(arr.shape[0], -1)

    df = pd.DataFrame(arr)

    csv_path = os.path.join(
        output_folder,
        "array_data.csv"
    )

    df.to_csv(csv_path, index=False)

    print(f"CSV Saved: {csv_path}")

    # GRAPH
    plt.figure(figsize=(10, 5))

    plt.plot(df.iloc[:, 0])

    plt.title("Array Data Graph")

    plt.xlabel("Index")

    plt.ylabel("Value")

    graph_path = os.path.join(
        output_folder,
        "array_graph.png"
    )

    plt.savefig(graph_path)

    plt.close()

    print(f"Graph Saved: {graph_path}")

# =====================================================
# IF MAIN OBJECT IS LIST
# =====================================================

elif isinstance(data, list):

    df = pd.DataFrame(data)

    csv_path = os.path.join(
        output_folder,
        "list_data.csv"
    )

    df.to_csv(csv_path, index=False)

    print(f"CSV Saved: {csv_path}")

    # GRAPH
    plt.figure(figsize=(10, 5))

    plt.plot(df.iloc[:, 0])

    plt.title("List Data Graph")

    plt.xlabel("Index")

    plt.ylabel("Value")

    graph_path = os.path.join(
        output_folder,
        "list_graph.png"
    )

    plt.savefig(graph_path)

    plt.close()

    print(f"Graph Saved: {graph_path}")

# =====================================================
# UNKNOWN TYPE
# =====================================================

else:

    print("Unsupported PKL structure.")

print("\nDONE!")