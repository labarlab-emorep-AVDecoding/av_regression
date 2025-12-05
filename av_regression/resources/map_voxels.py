"""Methods to map model coefficients to voxels.

NiftiArray : manage converting nii voxel values to arrays
submit_subprocess : submit and check for output of bash command
compute_regions : computes regions of the MNI x-y-z coordinates of
    cluster local maxima.
ImportanceMask : generate mask in template space from model output
gen_pdfs : generate a pdf of map images for each model and task
"""

import glob
from multiprocessing import Pool
import os
import re
import shutil
from xml.etree import ElementTree as ET
from typing import Tuple
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from PIL import Image
import numpy as np
import pandas as pd
import subprocess
import nibabel as nib
from av_regression.resources import variables


class NiftiArray:
    """Convert NIfTI to dataframe.

    Helper methods for converting 3D NIfTI files to 1D arrays
    and dataframes.

    Copied from func_model, another EmoRep package.

    Parameters
    ----------
    float_prec : int, optional
        Float precision of dataframe

    Attributes
    ----------
    rm_voxels : list
        Which voxels have only 0 in mask NIfTI, set
        by mask_coord

    Methods
    -------
    arr_to_df(arr)
        Convert 1D array to pd.DataFrame
    mask_coord(mask_path)
        Identify coordinates outside of group-level binary mask,
        sets rm_voxels attr
    nifti_to_arr(nifti_path)
        Convert 3D NIfTI to 1D array
    nifti_to_img(nifti_path)
        Convert NIfTI to Nibabel image

    Example
    -------
    na_obj = matrix.NiftiArray(4)
    na_obj.mask_coord("/path/to/mask/nii")
    img_flat = na_obj.nifti_to_arr("/path/to/nii")
    id_flat = na_obj.add_arr_id("ER0009", "movies", "fear", img_flat)
    df_flat = na_obj.arr_to_df(id_flat)

    """

    def __init__(self, float_prec: int = 4):
        """Initialize."""
        if not isinstance(float_prec, int):
            raise TypeError("Expected float_prec type int")
        # print("\tInitializing NiftiArray")
        self._float_prec = float_prec

    def _flatten_array(self, arr: np.ndarray) -> np.ndarray:
        """Flatten 3D array and keep xyz index."""
        idx_val = []
        for x in np.arange(arr.shape[0]):
            for y in np.arange(arr.shape[1]):
                for z in np.arange(arr.shape[2]):
                    idx_val.append(
                        [
                            f"{x}.{y}.{z}",
                            round(arr[x][y][z], self._float_prec),
                        ]
                    )
        idx_val_arr = np.array(idx_val, dtype=object)
        return np.transpose(idx_val_arr)

    def nifti_to_arr(self, nifti_path: str) -> np.ndarray:
        """Generate flat array of NIfTI voxel values."""
        img = self.nifti_to_img(nifti_path)
        img_data = img.get_fdata()
        img_flat = self._flatten_array(img_data)
        return img_flat

    def nifti_to_img(self, nifti_path: str):
        """Return Nibabel Image."""
        return nib.load(nifti_path)

    def arr_to_df(self, arr: np.ndarray, col_name: str) -> pd.DataFrame:
        """Make dataframe from flat array, drop indices in rm_voxels attr."""
        df = pd.DataFrame(np.transpose(arr), columns=["voxel_name", col_name])
        df = df.set_index("voxel_name")
        if hasattr(self, "rm_voxels"):
            df = df.drop(self.rm_voxels)
        return df

    def mask_coord(self, mask_path: str | os.PathLike):
        """Identify censoring coordinates from binary brain mask.

        Read-in binary values from a brain mask, vectorize, and identify
        coordinates of mask file outside of brain. Sets internal attribute
        holding coordinates to remove from beta dataframes.

        Parameters
        ----------
        mask_path : path
            Location of binary brain mask

        Attributes
        ----------
        rm_voxels : list
            Indices (voxel coordinates) to drop from beta dataframes

        """
        print("\tFinding coordinates to censor ...")
        img_flat = self.nifti_to_arr(mask_path)
        df_mask = self.arr_to_df(img_flat, "voxel_value")
        self.rm_voxels = df_mask.index[df_mask["voxel_value"] == 0.0].to_list()


class _MapMethods:
    """Voxel importance map methods.

    Adapted from func_model, another EmoRep package.

    Methods
    -------
    c3d_add()
        Add voxels maps together
    cluster()
        Identify clusters of voxel value, size, and NN

    """

    def c3d_add(self, add_list: list, out_path: str | os.PathLike):
        """Add 3D NIfTIs together."""
        bash_cmd = f"""\
            c3d \
                {" ".join(add_list)} \
                -accum -add -endaccum \
                -o {out_path}
        """
        _ = submit_subprocess(bash_cmd, out_path, "c3d-add")
        self._tpl_head(out_path)

    def _tpl_head(self, out_path: str | os.PathLike):
        """Fix header of conjunction files."""
        _ = submit_subprocess(
            f"3drefit -space MNI {out_path}", out_path, "afni-refit"
        )

    def cluster_afni(
        self,
        in_path: str | os.PathLike,
        nn: int = 1,
        size: int = variables.get_cluster_thresh(),
        vox_value: float = variables.get_voxel_zthresh(),
    ) -> str | os.PathLike:
        """Identify clusters of NN, size, and voxel value with AFNI."""

        print("\t\tRunning clustering!")
        out_path = in_path.replace(".nii.gz", "_clus.nii.gz")
        if len(out_path) > 256:
            print(
                "WARNING: Path with length >256. Cannot verify stability",
                out_path,
            )

        # It seems overwriting another creates an empty cluster txt
        if os.path.exists(out_path):
            os.remove(out_path)
        afni_cmd = f"""\
            3dClusterize \
                -nosum -1Dformat \
                -inset {in_path} \
                -idat 0 -ithr 0 \
                -NN {nn} \
                -clust_nvox {size} \
                -bisided -{vox_value} {vox_value} \
                -pref_map {out_path} \
                > {out_path.replace(".nii.gz", ".txt")}
        """
        try:
            _ = submit_subprocess(
                afni_cmd, out_path, "afni-clust", force_cont=False
            )
        except FileNotFoundError:
            print("\t\tWARNING: AFNI 3dClusterize failed!")
        return out_path

    def cluster(
        self,
        in_path: str | os.PathLike,
        nn: int = 1,
        size: int = variables.get_cluster_thresh(),
        vox_value: float = variables.get_voxel_zthresh(),
    ) -> str | os.PathLike:
        """Identify clusters of NN, size, and voxel value with FSL."""

        print("\t\tRunning clustering!")
        out_path = in_path.replace(".nii.gz", "_clus.nii.gz")
        if len(out_path) > 256:
            print(
                "WARNING: Path with length >256. Cannot verify stability",
                out_path,
            )

        # Get cluster locations from FSL's cluster in MNI space
        #   Clusters will be examined in FSL so it's helpful to have
        #   coordinates in FSL's space
        fsl_neighbors = int(6 * nn)
        if "_bi_" in os.path.basename(out_path):
            out_path = self._cluster_fsl_2sided(
                in_path, fsl_neighbors, size, vox_value
            )
        else:
            rep = "_clus.nii.gz"
            this_out_nifti = out_path.replace(rep, "_clus.nii.gz")
            out_clus = out_path.replace(rep, "_clus-fsl.txt")
            out_clus_lmax = out_path.replace(rep, "_clus-fsl-lmax.txt")
            cmd_fsl = f"""\
                cluster \
                    -i {in_path} \
                    --olmax={out_clus_lmax} \
                    -o {this_out_nifti} \
                    -t {vox_value} \
                    --connectivity={fsl_neighbors} \
                    --mm \
                    --peakdist=6 \
                    --minextent={size} \
                    > {out_clus}
            """
            try:
                _ = submit_subprocess(
                    cmd_fsl, out_clus, "fsl-clust", force_cont=False
                )
                # Add hemisphere, compute regions, and organize
                df_txt = pd.read_csv(out_clus, sep="\t")
                df_lmax = pd.read_csv(out_clus_lmax, sep="\t")
                df_lmax = df_lmax.drop(columns=["Unnamed: 5"])  # empty column
                df_lmax["Hemisphere"] = df_lmax["x"].apply(
                    lambda x: "R" if x > 0 else ("L" if x < 0 else "C")
                )
                df_lmax["Sign"] = df_lmax["Value"].apply(
                    lambda x: "+" if x > 0 else "-"
                )
                df_lmax = compute_regions(
                    df_lmax, save_raw=out_clus_lmax.replace(".txt", "-raw.csv")
                )
                df_lmax.to_csv(out_clus_lmax, sep="\t", index=False)
                self._organize_fsl_lmax(
                    df_txt, df_lmax, out_clus_lmax, bisided=False
                )
                self._organize_fsl_lmax(
                    df_txt, df_lmax, out_clus_lmax, bisided=False, top_num=1
                )
            except FileNotFoundError:
                print("\t\tWARNING: FSL cluster failed!")

        print("\t\tCompleted clustering!")
        return out_path

    def _merge_dfs(self, df_list: list[pd.DataFrame]) -> pd.DataFrame:
        """Merge the supplied dataframes on axis 0, handling empty input."""
        concat_list: list[pd.DataFrame] = []
        for this_df in df_list:
            if not this_df.empty:
                concat_list.append(this_df)
        if not concat_list:
            raise ValueError("No clusters in any supplied dfs!")
        return pd.concat(concat_list, axis=0)

    def _cluster_fsl_2sided(
        self,
        in_path: str | os.PathLike,
        fsl_neighbors: int = 6,
        size: int = variables.get_cluster_thresh(),
        vox_value: float = variables.get_voxel_zthresh(),
    ) -> str | os.PathLike:
        """Run 2-sided clustering with FSL."""

        # FSL doesn't have built-in 2-sided clustering,
        #   So split the nifti into one positive and one negative and
        #   cluster separately, then recombine cluster tables + nifti's
        out_path = in_path.replace(".nii.gz", "_clus.nii.gz")
        mask = ImportanceMask()  # for nifti headers

        # Save positive/negative nifti's
        nif = NiftiArray()
        img_flat = nif.nifti_to_arr(in_path)
        df_full = nif.arr_to_df(img_flat, "voxel_value")
        df_pos = df_full[df_full["voxel_value"] > 0]
        df_neg = df_full[df_full["voxel_value"] < 0]
        uni_out_paths = {"nifti": {}, "txt": {}, "txt_lmax": {}}
        # keep track of paths also

        # Build each nifti and run clustering on it
        for df_uni, name in zip([df_pos, df_neg], ["pos", "neg"]):
            # Build this nifti file
            arr_fill = mask._empty_matrix.copy()
            mult = -1 if name == "neg" else 1  # make negative not negative
            for voxel_name, row in df_uni.iterrows():
                x, y, z = voxel_name.split(".")
                arr_fill[int(x)][int(y)][int(z)] = row["voxel_value"] * mult
            emo_img = nib.Nifti1Image(
                arr_fill, affine=None, header=mask._img_header
            )
            uni_path = out_path.replace("_clus.nii.gz", f"_{name}.nii.gz")
            nib.save(emo_img, uni_path)

            # Run FSL clustering
            rep = "_clus.nii.gz"
            this_out_nifti = out_path.replace(rep, f"_clus_{name}.nii.gz")
            out_clus = out_path.replace(rep, f"_clus-fsl_{name}.txt")
            out_clus_lmax = out_path.replace(rep, f"_clus-fsl-lmax_{name}.txt")
            cmd_fsl = f"""\
                cluster \
                    -i {uni_path} \
                    --olmax={out_clus_lmax} \
                    -o {this_out_nifti} \
                    -t {vox_value} \
                    --connectivity={fsl_neighbors} \
                    --mm \
                    --peakdist=6 \
                    --minextent={size} \
                    > {out_clus}
            """
            try:
                _ = submit_subprocess(
                    cmd_fsl, out_clus, "fsl-clust", force_cont=False
                )
                uni_out_paths["nifti"][name] = this_out_nifti
                uni_out_paths["txt"][name] = out_clus
                uni_out_paths["txt_lmax"][name] = out_clus_lmax
            except FileNotFoundError:
                print("\t\tWARNING: FSL cluster failed!")
                continue

            # And can delete this one-sided intermediate file
            os.remove(uni_path)

        # Combine the cluster txt files into one df
        df_txt_pos = pd.read_csv(uni_out_paths["txt"]["pos"], sep="\t")
        df_txt_neg = pd.read_csv(uni_out_paths["txt"]["neg"], sep="\t")
        df_txt_pos["polar_idx"] = "p" + df_txt_pos["Cluster Index"].astype(str)
        df_txt_neg["polar_idx"] = "n" + df_txt_neg["Cluster Index"].astype(str)
        df_txt_neg["MAX"] = df_txt_neg["MAX"] * -1
        df_txt = self._merge_dfs([df_txt_pos, df_txt_neg])
        df_txt = df_txt.sort_values("Voxels", ascending=False).reset_index(
            drop=True
        )
        df_txt["Cluster Index"] = range(1, len(df_txt) + 1)

        # Produce new cluster-label mappings for the nifti's
        cluster_mapping = {"p": {}, "n": {}}
        for _, row in df_txt.iterrows():
            orig = row["polar_idx"]
            polarity = str(orig[0])
            orig_val = int(orig[1:])
            cluster_mapping[polarity][orig_val] = int(row["Cluster Index"])

        # Save the new cluster table as a txt and csv
        df_txt = df_txt.drop(columns=["polar_idx"])
        df_txt["Hemisphere"] = df_txt["COG X (mm)"].apply(
            lambda x: "R" if x > 0 else ("L" if x < 0 else "C")
        )
        df_txt["Sign"] = df_txt["MAX"].apply(lambda x: "+" if x > 0 else "-")
        full_txt_path = uni_out_paths["txt"]["pos"].replace("_pos.txt", ".txt")
        df_txt.to_csv(full_txt_path, sep="\t", index=False)
        # df_txt.to_csv(full_txt_path.replace(".txt", ".csv"), index=False)

        # Combine lmax files using the cluster mappings
        df_lmax_pos = pd.read_csv(uni_out_paths["txt_lmax"]["pos"], sep="\t")
        df_lmax_neg = pd.read_csv(uni_out_paths["txt_lmax"]["neg"], sep="\t")
        df_lmax_neg["Value"] = df_lmax_neg["Value"] * -1
        df_lmax_pos["Cluster Index"] = df_lmax_pos["Cluster Index"].map(
            cluster_mapping["p"]
        )
        df_lmax_neg["Cluster Index"] = df_lmax_neg["Cluster Index"].map(
            cluster_mapping["n"]
        )
        df_lmax = self._merge_dfs([df_lmax_pos, df_lmax_neg])
        df_lmax = df_lmax.sort_values(
            "Cluster Index", ascending=True
        ).reset_index(drop=True)
        df_lmax = df_lmax.drop(columns=["Unnamed: 5"])  # empty column

        # Also add hemisphere, compute regions, save
        df_lmax["Hemisphere"] = df_lmax["x"].apply(
            lambda x: "R" if x > 0 else ("L" if x < 0 else "C")
        )
        df_lmax["Sign"] = df_lmax["Value"].apply(
            lambda x: "+" if x > 0 else "-"
        )
        full_lmax_path = uni_out_paths["txt_lmax"]["pos"].replace(
            "_pos.txt", ".txt"
        )
        df_lmax = compute_regions(
            df_lmax, save_raw=full_lmax_path.replace(".txt", "-raw.csv")
        )
        df_lmax.to_csv(full_lmax_path, sep="\t", index=False)
        # df_lmax.to_csv(full_lmax_path.replace(".txt", ".csv"), index=False)
        self._organize_fsl_lmax(df_txt, df_lmax, full_lmax_path, bisided=True)
        self._organize_fsl_lmax(
            df_txt, df_lmax, full_lmax_path, bisided=True, top_num=1
        )

        # Read in each one-sided clustered nifti file
        img_flat_pos = nif.nifti_to_arr(uni_out_paths["nifti"]["pos"])
        df_pos_clus = nif.arr_to_df(img_flat_pos, "voxel_value")
        df_pos_clus = df_pos_clus[df_pos_clus["voxel_value"] != 0]
        img_flat_neg = nif.nifti_to_arr(uni_out_paths["nifti"]["neg"])
        df_neg_clus = nif.arr_to_df(img_flat_neg, "voxel_value")
        df_neg_clus = df_neg_clus[df_neg_clus["voxel_value"] != 0]

        # Re-label the nifti files and combine into one df
        df_pos_clus["voxel_value"] = df_pos_clus["voxel_value"].map(
            cluster_mapping["p"]
        )
        df_neg_clus["voxel_value"] = df_neg_clus["voxel_value"].map(
            cluster_mapping["n"]
        )
        df_clus = pd.concat([df_pos_clus, df_neg_clus], axis=0)

        # Lastly, save as one nifti file
        arr_fill = mask._empty_matrix.copy().astype(np.int16)  # int for labels
        for voxel_name, row in df_clus.iterrows():
            x, y, z = voxel_name.split(".")
            arr_fill[int(x)][int(y)][int(z)] = row["voxel_value"]
        emo_img = nib.Nifti1Image(
            arr_fill, affine=None, header=mask._img_header
        )
        nib.save(emo_img, out_path)

        # Also clean out the intermediate files
        uni_paths_flat = [
            v for inner in uni_out_paths.values() for v in inner.values()
        ]
        for p in uni_paths_flat:
            os.remove(p)

        return out_path

    def _organize_fsl_lmax(
        self,
        df_txt: pd.DataFrame,
        df_lmax: pd.DataFrame,
        lmax_path: str | os.PathLike,
        bisided: bool,
        top_num: int = -1,
    ):
        """Adjusts FSL local maxima table and writes to a csv.

        Optionally include only the top n maxima per cluster by supplying
        top_num."""

        # Organize lmax a bit
        idx_val_map = dict(zip(df_txt["Cluster Index"], df_txt["Voxels"]))
        df_lmax["Voxels"] = df_lmax["Cluster Index"].map(idx_val_map)
        ascend = bisided
        df_lmax["Value_abs"] = df_lmax["Value"].abs()
        df_lmax = df_lmax.sort_values(
            ["Cluster Index", "Value_abs"], ascending=[ascend, False]
        )

        # Could take top 3 local extrema each cluster
        if top_num > 0:
            df_lmax = (
                df_lmax.groupby("Cluster Index", group_keys=False)
                .head(top_num)
                .copy()
                .reset_index(drop=True)
            )
            out_path = lmax_path.replace(".txt", f"-form-top{top_num}.csv")
        else:
            df_lmax = df_lmax.reset_index(drop=True)
            out_path = lmax_path.replace(".txt", "-form.csv")

        # And save
        df_lmax["Voxels"] = df_lmax.groupby("Cluster Index")[
            "Voxels"
        ].transform(lambda x: [x.iloc[0]] + [""] * (len(x) - 1))
        base_cols = ["Voxels", "Value", "x", "y", "z"]
        computed_cols = ["Hemisphere", "Region"]
        kept_cols = base_cols + computed_cols
        df_lmax[kept_cols].to_csv(out_path)

    def _merge_avparams(self, target: str, task: str):
        """Methods to merge AV parametric modulation results."""

        # Note: This code is very similar to a section of _cluster_fsl_2sided
        # In an ideal case, that section would be its own method,
        #   and accommodate both FSL cluster and avparams files
        # But I'm crunched on time so this will do

        print(f"Merging parametric modulation files: {target} {task}")

        # Get relevant paths
        uni_out_paths = {
            # "nifti": ..., No need to get the nifti paths
            "txt": variables.get_avparam_maps(
                "cluster_zstat1_std", target, task, "txt"
            ),
            "txt_lmax": variables.get_avparam_maps(
                "lmax_zstat1_std", target, task, "txt"
            ),
        }

        # Combine the cluster txt files into one df
        df_txt_pos = pd.read_csv(uni_out_paths["txt"]["pos"], sep="\t")
        df_txt_neg = pd.read_csv(uni_out_paths["txt"]["neg"], sep="\t")
        df_txt_pos["polar_idx"] = "p" + df_txt_pos["Cluster Index"].astype(str)
        df_txt_neg["polar_idx"] = "n" + df_txt_neg["Cluster Index"].astype(str)
        df_txt_neg["Z-MAX"] = df_txt_neg["Z-MAX"] * -1
        df_txt = self._merge_dfs([df_txt_pos, df_txt_neg])
        if df_txt.empty:
            return ""
        df_txt = df_txt.sort_values("Voxels", ascending=False).reset_index(
            drop=True
        )
        df_txt["Cluster Index"] = range(1, len(df_txt) + 1)

        # Produce new cluster-label mappings for the nifti's
        cluster_mapping = {"p": {}, "n": {}}
        for _, row in df_txt.iterrows():
            orig = row["polar_idx"]
            polarity = str(orig[0])
            orig_val = int(orig[1:])
            cluster_mapping[polarity][orig_val] = int(row["Cluster Index"])

        # Save the new cluster table as a txt and csv
        df_txt = df_txt.drop(columns=["polar_idx"])
        df_txt["Hemisphere"] = df_txt["Z-COG X (mm)"].apply(
            lambda x: "R" if x > 0 else ("L" if x < 0 else "C")
        )
        df_txt["Sign"] = df_txt["Z-MAX"].apply(lambda x: "+" if x > 0 else "-")
        full_txt_path = str(uni_out_paths["txt"]["pos"]).replace(
            "Pos.txt", ".txt"
        )
        df_txt.to_csv(full_txt_path, sep="\t", index=False)
        # df_txt.to_csv(full_txt_path.replace(".txt", ".csv"), index=False)

        # Combine lmax files using the cluster mappings
        df_lmax_pos = pd.read_csv(uni_out_paths["txt_lmax"]["pos"], sep="\t")
        df_lmax_neg = pd.read_csv(uni_out_paths["txt_lmax"]["neg"], sep="\t")
        df_lmax_neg["Z"] = df_lmax_neg["Z"] * -1
        df_lmax_pos["Cluster Index"] = df_lmax_pos["Cluster Index"].map(
            cluster_mapping["p"]
        )
        df_lmax_neg["Cluster Index"] = df_lmax_neg["Cluster Index"].map(
            cluster_mapping["n"]
        )
        df_lmax = self._merge_dfs([df_lmax_pos, df_lmax_neg])
        df_lmax = df_lmax.sort_values(
            "Cluster Index", ascending=True
        ).reset_index(drop=True)
        df_lmax = df_lmax.drop(columns=["Unnamed: 5"])  # empty column

        # Also add hemisphere, compute regions, save
        df_lmax["Hemisphere"] = df_lmax["x"].apply(
            lambda x: "R" if x > 0 else ("L" if x < 0 else "C")
        )
        df_lmax["Sign"] = df_lmax["Z"].apply(lambda x: "+" if x > 0 else "-")
        full_lmax_path = str(uni_out_paths["txt_lmax"]["pos"]).replace(
            "Pos.txt", ".txt"
        )
        df_lmax = compute_regions(
            df_lmax, save_raw=full_lmax_path.replace(".txt", "-raw.txt")
        )
        df_lmax.to_csv(full_lmax_path, sep="\t", index=False)
        # df_lmax.to_csv(full_lmax_path.replace(".txt", ".csv"), index=False)
        df_lmax = df_lmax.rename(columns={"Z": "Value"})
        self._organize_fsl_lmax(df_txt, df_lmax, full_lmax_path, bisided=True)
        self._organize_fsl_lmax(
            df_txt, df_lmax, full_lmax_path, bisided=True, top_num=1
        )


def submit_subprocess(
    bash_cmd: str,
    chk_path: str | os.PathLike,
    job_name: str,
    force_cont: bool = False,
) -> str | os.PathLike:
    """Submit bash command as subprocess.

    Check for output file after submission, print stdout
    and stderr if output file is not found.

    Copied from func_model, another EmoRep package.

    Parameters
    ----------
    bash_cmd : str
        Bash command
    chk_path : path
        Location of generated file
    job_name : str
        Identifier for error messages
    force_cont : bool, optional
        Skip file check, raising FileNotFoundError

    Returns
    -------
    str, os.PathLike, None
        Location of generated file

    Raises
    ------
    FileNotFoundError
        Expected output file not detected

    """
    h_sp = subprocess.Popen(
        bash_cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    h_out, h_err = h_sp.communicate()
    h_sp.wait()
    if force_cont:
        return
    if not os.path.exists(chk_path):
        print(
            f"""\n
            {job_name} failed!
                command : {bash_cmd}
                stdout : {h_out}
                stderr : {h_err}\n
        """
        )
        raise FileNotFoundError(f"Expected to find file : {chk_path}")
    return chk_path


def compute_regions(
    df: pd.DataFrame,
    fsl_query: bool = False,
    trim_cols: bool = True,
    save_raw: str | os.PathLike = "",
) -> pd.DataFrame:
    """Computes regions of the MNI x-y-z coordinates of the input local
    maxima dataframe. Uses cortical, subcortical, cerebellar, and brainstem
    atlases.

    Expected to be run on local maxima files. However, it will work as long
    as the input dataframe has columns titled "x", "y", and "z", which are
    the x-y-z in MNI space.

    Highly recommended to use fsl_query=False. fsl_query=True will use FSL's
    atlasquery command, whereas fsl_query=False will read in the
    FSL atlases directly and identify regions, which is significantly
    faster."""

    # Get columns for later, either trimmed or untrimmed
    cols = list(df.columns) + ["Region", "Percent"]
    if not trim_cols:
        cols += [
            f
            for name in variables.get_atlas_paths().keys()
            for f in (f"Region ({name})", f"Percent ({name})")
        ]

    # Compute regions
    if not fsl_query:
        # Read in atlases directly and compute region
        print("\t\tComputing regions of local maxima!")
        atlas = _get_atlases()
        df_regions = df.apply(
            lambda row: pd.Series(
                _get_region(row["x"], row["y"], row["z"], atlas)
            ),
            axis=1,
        )
    else:
        # Or use FSL's atlasquery command for each coordinate
        print("\t\tComputing regions of local maxima using FSL's atlasquery!")
        df_regions = df.apply(
            lambda row: pd.Series(
                _fsl_atlasquery(row["x"], row["y"], row["z"])
            ),
            axis=1,
        )

    # Add a single identified region from all atlases and return
    pct_cols = [x for x in df_regions.columns if "Percent " in x]
    reg_cols = [x for x in df_regions.columns if "Region " in x]
    df_regions[["Region", "Percent"]] = df_regions.apply(
        _collapse_regions, axis=1, args=(reg_cols, pct_cols)
    )
    df = pd.concat([df, df_regions], axis=1)
    if save_raw and fsl_query:
        df.to_csv(save_raw)
    elif save_raw:
        cols2 = cols + [
            x
            for k in atlas.keys()
            for x in (f"Region ({k})", f"Percent ({k})")
        ]
        cols2 = [x for x in cols2 if x in df.columns]
        df[cols2].to_csv(save_raw)
    return df[cols]


def _get_region(x: int, y: int, z: int, atlas: dict) -> dict:
    """Compute the region of MNI coords from different atlases."""

    # Identify the region at these coords in each atlas
    output, backup = {}, {}
    for name, atlas_dict in atlas.items():
        # Get the voxel
        voxel = _mni_to_voxel(x, y, z, atlas_dict["affine"])

        # Verify all coords valid
        if not all(
            0 <= i < s for i, s in zip(voxel, atlas_dict["data"].shape)
        ):
            raise ValueError("Voxel is out of bounds!")

        # Find the probabilities at this voxel
        prob = atlas_dict["data"][voxel]
        if name == "Brainstem":
            # Brainstem is binary
            val = atlas_dict["data"][voxel]
            if val > 0:
                output[f"Region ({name})"] = atlas_dict["labels"][val]
                output[f"Percent ({name})"] = 100
            continue
        top_pct = prob.max()
        if top_pct == 0:
            continue

        # Get the region name and handle ties
        label_idxs = np.where(prob == top_pct)[0]
        region_names = [
            atlas_dict["labels"].get(x, f"Unknown ({x})") for x in label_idxs
        ]

        # Exclude certain non-specific regions
        kept_regions = [
            x
            for x in region_names
            if not any(
                x.endswith(reg)
                for reg in ["Cerebral Cortex", "Cerebral White Matter"]
            )
        ]
        if not kept_regions:
            top_reg = " / ".join(region_names)
            backup[f"Region ({name})"] = top_reg
            backup[f"Percent ({name})"] = int(round(top_pct))
            continue

        # And specify the region(s)
        top_reg = " / ".join(kept_regions)
        output[f"Region ({name})"] = top_reg
        output[f"Percent ({name})"] = int(round(top_pct))

    # If output didn't find anything, try backup
    if not output:
        return backup
    return output


def _mni_to_voxel(x: int, y: int, z: int, affine: np.ndarray) -> tuple:
    """Converts MNI coordinates to voxel index."""
    mni_coords = np.asarray((x, y, z))
    ijk = np.linalg.inv(affine) @ np.append(mni_coords, 1)
    return tuple(np.round(ijk[:3]).astype(int))


def _get_atlases() -> dict:
    """Read in atlas data for region identification.

    Atlases used:
    - Via FSL,
        - Harvard-Oxford Cortical Structural Atlas
        - Harvard-Oxford Subcortical Structural Atlas
        - Cerebellar Atlas in MNI152 space after normalization with FNIRT
    - Harvard Ascending Arousal Network Atlas - Version 2.0

    All atlases are in MNI152 space.
    If available, probability versions are used.
    """

    # Collect atlas information
    atlas_paths = variables.get_atlas_paths()
    atlas = {}
    for name, atlas_vals in atlas_paths.items():
        if name == "Brainstem":
            continue
        img = nib.load(atlas_vals["data"])
        atlas[name] = {
            "data": img.get_fdata(),
            "affine": img.affine,
            "labels": _load_labels_from_xml(atlas_vals["labels"]),
        }

    # And get the brainstem information, slightly different format
    img = nib.load(atlas_paths["Brainstem"]["data"])
    atlas["Brainstem"] = {
        "data": img.get_fdata(),
        "affine": img.affine,
        "labels": _get_brainstem_labels(),
    }

    return atlas


def _load_labels_from_xml(xml_path: str | os.PathLike) -> dict[int, str]:
    """Load labels from an atlas xml file."""

    tree = ET.parse(xml_path)
    root = tree.getroot()
    labels = {}
    for label in root.findall(".//label"):
        index = int(label.get("index"))
        name = label.text.strip()
        labels[index] = name

    return labels


def _get_brainstem_labels() -> dict:
    """Returns a dictionary of brainstem key to label mappings.

    Uses Harvard Ascending Arousal Network (AAN) Version 2.0:
    Edlow, BL; Kinney, HC (2023), Harvard Ascending Arousal Network Atlas -
    Version 2.0, Dryad Digital Repository,
    https://doi.org/10.5061/dryad.zw3r228d2
    """

    return {
        0: "Unknown",
        7201: "Dorsal Raphe",
        7202: "Median Raphe",
        7203: "Periaqueductal Grey",
        7204: "Ventral Tegmental Area",
        7205: "Locus Coeruleus",
        7206: "Laterodorsal Tegmental Nucleus",
        7207: "Mesencephalic Reticular Formation",
        7208: "Parabrachial Complex",
        7209: "Pontis Oralis",
        7210: "Pedunculotegmental Nucleus",
        7301: "Left Locus Coeruleus",
        7302: "Left Laterodorsal Tegmental Nucleus",
        7303: "Left Mesencephalic Reticular Formation",
        7304: "Left Parabrachial Complex",
        7305: "Left Pontis Oralis",
        7306: "Left Pedunculotegmental Nucleus",
        7401: "Right Locus Coeruleus",
        7402: "Right Laterodorsal Tegmental Nucleus",
        7403: "Right Mesencephalic Reticular Formation",
        7404: "Right Parabrachial Complex",
        7405: "Right Pontis Oralis",
        7406: "Right Pedunculotegmental Nucleus",
    }


def _collapse_regions(
    row: pd.Series, reg_cols: list, pct_cols: list
) -> pd.Series:
    """Collapses multiple identified regions to one value."""

    data = []
    for reg_col, pct_col in zip(reg_cols, pct_cols):
        pct = row[pct_col]
        reg = row[reg_col]
        if pd.notna(reg) and pd.notna(pct):
            data.append((pct, reg))
    data.sort(reverse=True, key=lambda x: x[0])

    # Could keep regions identified in different atlases...
    # reg_str = " / ".join(f"{reg} ({pct:.1f}%)" for pct, reg in data)
    # pct_str = " / ".join(f"{pct:.1f}%" for pct, _ in data)
    # return pd.Series({"Region": reg_str, "Region Probability": pct_str})

    # Keep whichever reported the highest probability
    if len(data) == 0:
        pct, reg = 0, "NA"
        print("WARNING! No region found!")
    else:
        pct, reg = data[0]
    return pd.Series({"Region": reg, "Region Probability": pct})


def _fsl_atlasquery(x: int, y: int, z: int) -> dict:
    """Compute the region MNI xyz coords are in using FSL's atlasquery."""

    output, backup = {}, {}
    for atlas, name in [
        ("Harvard-Oxford Cortical Structural Atlas", "Cortical"),
        ("Harvard-Oxford Subcortical Structural Atlas", "Subcortical"),
        (
            "Cerebellar Atlas in MNI152 space after normalization with FNIRT",
            "Cerebellar",
        ),
    ]:
        # Query this atlas
        bash_cmd = f"""\
            atlasquery \
                -a '{atlas}' \
                -c {x},{y},{z}
        """
        h_sp = subprocess.Popen(
            bash_cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        h_out, h_err = h_sp.communicate()
        h_sp.wait()
        if len(h_err) > 0:
            raise ValueError(f"fsl_atlasquery failed! h_err: {h_err.decode()}")

        # Stop if nothing found
        out = h_out.decode()
        if "No label found!" in out:
            continue

        # Parse the regions
        regions_only = out.split("<br>")[-1]
        top_splits = regions_only.split("%")
        top_reg = re.sub(r", \d{1,2}$", "", top_splits[1]).strip()

        # Filter non-descriptive regions
        if any(
            reg in top_reg
            for reg in ["Cerebral Cortex", "Cerebral White Matter"]
        ):
            backup[f"Region ({name})"] = top_reg
            backup[f"Percent ({name})"] = int(top_splits[0])
            continue

        # And save these values
        output[f"Region ({name})"] = top_reg
        output[f"Percent ({name})"] = int(top_splits[0])

    if not output:
        return backup
    return output


class ImportanceMask(NiftiArray, _MapMethods):
    """Convert a dataframe of classifier values into a NIfTI mask.

    Reference a template to derive header information and start a
    matrix of the same size. Populate said matrix was row values
    from a supplied dataframe.

    Inherits general.matrix.NiftiArray, _MapMethods

    Copied from func_model, another EmoRep package, and expanded.

    Parameters
    ----------
    tpl_path : path
        Location and name of template

    Methods
    -------
    coef_mask
        Generate masks from regression coefficients.
    sql_masks
        Pull data from db_emorep.tbl_plsda_* to generate masks

    Example
    -------
    im_mask = group.ImportanceMask(Path)
    for emo in variables.get_emotions():
        mask_path = im_mask.sql_masks(*args)

    """

    def __init__(
        self, tpl_path: str | os.PathLike = variables.template_path()
    ):
        """Initialize."""
        # print("Initializing ImportanceMask")
        super().__init__()
        if not os.path.exists(tpl_path):
            raise FileNotFoundError(f"Missing file : {tpl_path}")
        self._tpl_path = tpl_path
        self._mine_template()

    def _mine_template(self):
        """Mine a NIfTI template for information.

        Capture the NIfTI header and generate an empty
        np.ndarray of the same size as the template.

        Attributes
        ----------
        _img_header : obj, nibabel.nifti1.Nifti1Header
            Header data of template
        _empty_matrix : np.ndarray
            Matrix containing zeros that is the same size as
            the template.

        """
        # print(f"\tMining domain info from : {self._tpl_path}")
        img = self.nifti_to_img(self._tpl_path)
        img_data = img.get_fdata()
        self._img_header = img.header
        self._empty_matrix = np.zeros(img_data.shape)

    def coef_mask(
        self,
        model_name: str,
        group_name: str,
        target_name: str,
        task_name: str,
        preproc_type: str,
        tpl_type: str,
        split_name: str,
        subset: float = 1,
        binary: bool = False,
        cluster: bool = False,
        polarity: bool = False,
    ) -> str | os.PathLike:
        """Generate mask from coefficients data.

        Parameters
        ----------
        model_name : {"pls", "elasticnet", "elasticnet-pcr", "ridge",\
                "ridge-pcr", "lasso", "lasso-pcr", "svr-linear", \
                "svr-linear-pcr"}
            Name of model to be visualized
        group_name : {"group", "indiv", "mixed"}
            Which block-level group
        target_name : {"arousal", "valence", "av-arousal", "av-valence"}
            The model target
        task_name : {"movies", "scenarios", "combined"}
            The model task
        preproc_type : {"scaled", "smoothed"}
            Preprocessing type
        tpl_type : {"whole", "cortex", "control", "default", "dorsattn",\
                "limbic", "salventattn", "somatomotor", "visual",
                "control_scen", "default_scen", "dorsattn_scen",\
                "limbic_scen","salventattn_scen", "somatomotor_scen",\
                "visual_scen"}
            Template used when extracting beta weights
        split_name : {"all", "low", "high", "low-median", "high-median"}
            The model's data splitting
        subset : float, optional, default=1
            The subset of data to be used. >0 and <=1
        binary : bool, optional
            True for binary and False for importance
        cluster : bool, optional
            Whether to conduct cluster thresholding, for use when binary=True
        polarity : bool, optional
            True to keep coefficients positive/negative

        Returns
        -------
        str, os.PathLike
            Location of generated mask

        """

        print(
            f"\tBuilding map for {model_name}, {group_name}, "
            + f"{target_name}, {task_name}, {split_name}, "
            + f"binary = {binary}, polarity = {polarity} ..."
        )

        # Check for required attrs and validate arguments within get_config
        if not hasattr(self, "_empty_matrix") and not hasattr(
            self, "_img_header"
        ):
            raise AttributeError(
                "Attributes _empty_matrix, _img_header "
                + "required. Try ImportanceMask._mine_template."
            )
        if isinstance(target_name, list):
            # This wouldn't be caught by the arg validation in get_config...
            raise ValueError(f"Unexpected map_voxels target : {target_name}")
        cfg = variables.get_config(
            model_name,
            group_name,
            target_name,
            task_name,
            subset,
            split_name,
            preproc_type,
            tpl_type,
            random_state=-1,
            is_null=False,
        )
        zthresh = variables.get_voxel_zthresh() if binary else 0
        out_path = variables.figures_mapping(cfg, binary, polarity, zthresh)
        if os.path.exists(out_path):
            print("\t\tMap already exists! Continuing...")
            return

        # Read in the df and filter as needed
        df_coef = _read_coef(cfg)
        self.z_col = variables.get_z_col()
        if binary:
            df_coef = _binarize_coef(df_coef, self.z_col, zthresh)
            df_coef = df_coef[df_coef[self.z_col] == 1]

        # If not polarity, take abs and use that
        if not polarity:
            df_coef["coef_z_abs"] = np.abs(df_coef[self.z_col])
            self.z_col = "coef_z_abs"

        # Build and write NIfTI file
        arr_fill = self._empty_matrix.copy()
        for voxel_name, row in df_coef.iterrows():
            x, y, z = voxel_name.split(".")
            arr_fill[int(x)][int(y)][int(z)] = row[self.z_col]
        emo_img = nib.Nifti1Image(
            arr_fill, affine=None, header=self._img_header
        )
        nib.save(emo_img, out_path)

        # If desired, cluster and write unsalted version
        if cluster:
            vox_value = 1 if binary else variables.get_voxel_zthresh()
            cluster_path = self.cluster(out_path, vox_value=vox_value)
            if not os.path.exists(cluster_path):
                return out_path

            # Filter to only coefficients that exist in clusters
            self.unsalt(out_path, cluster_path, df_coef)

        return out_path

    def unsalt(
        self,
        orig_path: str | os.PathLike,
        cluster_path: str | os.PathLike,
        df_coef: pd.DataFrame,
    ):
        """Keep only coefficients existing in clusters."""

        # get it? Like salt and pepper noise
        # Read clustered version and filter to only voxels in clusters
        nif = NiftiArray()
        img_flat = nif.nifti_to_arr(cluster_path)
        df_mask = nif.arr_to_df(img_flat, "voxel_value")
        vox_clus = df_mask.index[df_mask["voxel_value"] != 0.0].to_list()
        df_coef = df_coef.loc[vox_clus]

        # Save this verion
        arr_fill = self._empty_matrix.copy()
        for voxel_name, row in df_coef.iterrows():
            x, y, z = voxel_name.split(".")
            arr_fill[int(x)][int(y)][int(z)] = row[self.z_col]
        emo_img = nib.Nifti1Image(
            arr_fill, affine=None, header=self._img_header
        )
        unsalted_path = orig_path.rsplit(".nii.gz", 1)[0] + "_unsalted.nii.gz"
        nib.save(emo_img, unsalted_path)

    def conjunct_analysis(
        self,
        model_code: str,
        group: str,
        target: str,
        task: str,
        split: str,
        preproc: str,
        tpl: str,
        cluster: bool = False,
    ) -> str | os.PathLike:
        """Merge coefficient masks across models.

        Parameters
        ----------
        model_code : str
            A code indicating models to overlap
        group : {"group", "indiv", "mixed"}
            Which block-level group
        target : {"arousal", "valence"}
            The model target
        task : {"movies", "scenarios", "combined"}
            The model task
        split : {"all", "high", "low", "high-median", "low-median"}
            The target splitting
        preproc : {"scaled", "smoothed"}
            Preprocessing type
        tpl : {"whole", "cortex", "control", "default", "dorsattn", "limbic",\
                "salventattn", "somatomotor", "visual", "control_scen",\
                "default_scen", "dorsattn_scen", "limbic_scen",\
                "salventattn_scen", "somatomotor_scen", "visual_scen"}
            Template used when extracting beta weights
        subset : float, optional, default=1
            The subset of data to be used. >0 and <=1
        cluster : bool, optional
            Whether to conduct cluster thresholding, for use when binary=True

        Returns
        -------
        str, os.PathLike
            Location of generated mask

        """

        # Use binary b/c importance doesn't add as well...
        binary = True
        binary_str = "binary" if binary else "importance"

        print(
            f"\tBuilding conjunct map for {group} {target}, {task}, "
            + f"split = {split}, binary = {binary}, models = {model_code} ..."
        )

        # Skip if it exists...
        out_path = os.path.join(
            variables.figures_mapping(),
            "maps",
            "conjunct",
            f"{target}_{binary_str}",
            f"map_conjunct-{model_code}_{binary_str}_{group}_{target}_"
            + f"{task}_{split}_{preproc}_{tpl}.nii.gz",
        )
        if os.path.exists(out_path):
            print("\t\tMap already exists! Continuing...")
            return
        variables.check_path(out_path)

        # Note that different models have different effectiveness...
        # These maps can show regions often used but isn't the whole story

        # Get list of models from model code
        #   Instead of long string in filenames for which models,
        #   use the fact that model first letters are unique,
        #   also add 1 if PCR and 0 for non-PCR
        #   Ex. e1p0r0 is ElasticNet-PCR, PLS, and Ridge
        model_list, model_code = self._get_model_code(model_code)

        # Collect all the model coefficients df in a list
        self.z_col = variables.get_z_col()
        df_models = []
        for _, model in enumerate(model_list):
            # Read in the coefficients
            cfg = variables.get_config(
                model,
                group,
                target,
                task,
                1,
                split,
                preproc,
                tpl,
                random_state=-1,
                is_null=False,
            )
            df_coef = _read_coef(cfg)

            # Adjust for binary or importance
            if binary:
                # Set >threshold values to 1, rest to 0
                df_coef = _binarize_coef(
                    df_coef, self.z_col, z_thresh=variables.get_voxel_zthresh()
                )
            else:
                # Abs before avg, we don't want signs cancelling out
                df_coef[self.z_col] = df_coef[self.z_col].abs()

            # Add to dataframe
            df_coef = df_coef.add_prefix(f"{model}_")
            df_models.append(df_coef)

        # Combine into one df
        df_all = pd.concat(df_models, axis=1)

        # Avg the coefficients
        cols = [x for x in df_all.columns if self.z_col in x]
        self.z_col = "coef_conjunct"
        df_all[self.z_col] = df_all[cols].mean(axis=1)
        # if importance, these values aren't z-scores anymore...

        # Build and write NIfTI file
        arr_fill = self._empty_matrix.copy()
        for voxel_name, row in df_all.iterrows():
            x, y, z = voxel_name.split(".")
            arr_fill[int(x)][int(y)][int(z)] = row[self.z_col]
        emo_img = nib.Nifti1Image(
            arr_fill, affine=None, header=self._img_header
        )
        nib.save(emo_img, out_path)

        # If desired, cluster and write unsalted version
        if cluster:
            vox_value = 0.4 if binary else variables.get_voxel_zthresh()
            cluster_path = self.cluster(out_path, vox_value=vox_value)
            if not os.path.exists(cluster_path):
                return out_path

            # Filter to only coefficients that exist in clusters
            self.unsalt(out_path, cluster_path, df_all)

        return out_path

    def _get_model_code(self, code: str) -> Tuple[list, str]:
        """Verify a model code and return its associated list.

        Used as an alternative to long strings in filenames specifying every
        model."""

        # Build list of models from model code
        #   Instead of long string in filenames for which models,
        #   use the fact that model first letters are unique,
        #   also add 1 if PCR and 0 for non-PCR
        #   Ex. e1p0r0 is ElasticNet-PCR, PLS, and Ridge

        # First, verify alphabetical order
        #   every letter is followed by a 0 or 1 so get even indexes and sort
        check = [
            code[idx : idx + 2] for idx in range(0, len(code), 2)  # noqa E203
        ]
        code_list = sorted(check)
        code = "".join(code_list)

        # Now specify model list
        mapping = {
            "e": "elasticnet",
            "l": "lasso",
            "p": "pls",
            "r": "ridge",
            "s": "svr-linear",
        }
        model_list = [
            mapping[p[0]] + ("-pcr" if p[1] == "1" else "") for p in code_list
        ]
        if len(model_list) < 2:
            raise ValueError(f"invalid model_code : {code}")
        # Individual models verified later...

        return model_list, code

    def conjunct_analysis_c3d(
        self,
        group: str,
        target: str,
        task: str,
        preproc: str,
        tpl: str,
    ) -> str | os.PathLike:
        """Merge coefficient masks across models using c3d.

        Parameters
        ----------
        group : {"group", "indiv", "mixed"}
            Which block-level group
        target : {"arousal", "valence", "av-arousal", "av-valence"}
            The model target
        task : {"movies", "scenarios", "combined"}
            The model task
        preproc : {"scaled", "smoothed"}
            Preprocessing type
        tpl : {"whole", "cortex", "control", "default", "dorsattn", "limbic",\
                "salventattn", "somatomotor", "visual", "control_scen",\
                "default_scen", "dorsattn_scen", "limbic_scen",\
                "salventattn_scen", "somatomotor_scen", "visual_scen"}
            Template used when extracting beta weights

        Returns
        -------
        str, os.PathLike
            Location of generated mask

        """

        # Use binary b/c importance doesn't add as well...
        binary = True

        print(
            f"\tBuilding conjunct (c3d) map for {target}, {task}, "
            + f"binary = {binary} ..."
            + "\n\tIt is recommended to use conjunct_analysis instead"
        )

        # Get applicable maps
        binary_str = "binary" if binary else "importance"
        to_add = ["elasticnet-pcr", "lasso-pcr", "pls", "ridge", "svr-linear"]
        model_code = "".join(
            (m[0] + "1") if "-pcr" in m else m[0] for m in sorted(to_add)
        )
        map_list = []
        for model in to_add:
            path = os.path.join(
                variables.figures_mapping(),
                "maps",
                f"{model}",
                f"{target}_{binary_str}",
                f"map_{model}_{binary_str}_{group}_"
                + f"{target}_{task}_{preproc}_{tpl}.nii.gz",
            )
            if not os.path.exists(path):
                raise FileNotFoundError(f"File missing : {path}")
            map_list.append(path)

        # Set output path for conjunct map
        out_path = os.path.join(
            variables.figures_mapping(),
            "maps",
            "conjunct",
            f"{target}_{binary_str}",
            f"map_conjunct-{model_code}_{binary_str}_{group}_{target}_"
            + f"{task}_{preproc}_{tpl}_c3d.nii.gz",
        )
        variables.check_path(out_path)

        # And run the conjunct analysis
        self.c3d_add(map_list, out_path)
        # these are no longer z-scores... just sums


def _read_coef(cfg: dict) -> pd.DataFrame:
    """Produce a coefficients dataframe.

    Reads coefficients file for each iteration of a model.
    Averages across all folds of all iterations, then z-scores.
    """

    # For each random state, read the coefficients dataframe
    df_iter = []
    rs_list = variables.get_rs(cfg["is_null"])
    for rs in rs_list:
        cfg["rs"] = rs
        path = variables.figures_regression(cfg, "df-coef", filetype="csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, header=0, index_col=0)
        df = df.mean(axis=1).to_frame()  # helps memory to avg some now
        df = df.add_prefix(f"rs{rs}_")
        df_iter.append(df)

    # Confirm there are actually coefficients
    if not df_iter:
        raise FileNotFoundError(f"No coefficients found at: {path}")
    elif len(df_iter) != len(rs_list):
        print(
            f"\t\tWARNING: Did not find all {len(rs_list)} "
            + f"coefficients files for model : {os.path.basename(path)}"
        )

    # Combine into one df
    df_coef = pd.concat(df_iter, axis=1)

    # Average coefficients across folds and z-score
    avg_col = "coef_avg"
    df_avg = df_coef.mean(axis=1).to_frame(avg_col)
    mean = df_avg[avg_col].mean()
    std = df_avg[avg_col].std()
    df_avg["coef_z"] = (df_avg[avg_col] - mean) / std

    return df_avg


def _binarize_coef(
    df_coef: pd.DataFrame,
    col: str,
    z_thresh: float = variables.get_voxel_zthresh(),
) -> pd.DataFrame:
    """Binarize a z-scored coefficients dataframe."""

    df_coef[col] = (df_coef[col].abs() > z_thresh).astype(int)
    return df_coef


def gen_pdfs(style: str):
    """Generate a pdf of map images for each model and task."""

    # Verify styles
    if style not in ["afni", "mricrogl"]:
        return ValueError(f"Style incorrectly specified : {style}")

    # Set up a temporary directory for compressed images
    temp_dir = os.path.join(variables.figures_mapping(), "_temp")
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)

    # Loop through misc settings, generating pdfs
    for m, g, b, t, s, pr, tp, av, p in [
        (m, g, b, t, s, pr, tp, av, p)
        for m in [
            "ridge",
            "elasticnet-pcr",
            "lasso-pcr",
            "pls",
            "svr-linear",
            "conjunct-e1l1p0r0s0",
        ]
        for g in ["group", "indiv", "mixed"]
        for b in ["importance", "binary"]
        for t in ["movies", "scenarios"]
        for s in ["all", "low", "high"]  # , "low-median", "high-median"]
        for pr in ["smoothed"]  # currently only preproc smoothed
        for tp in ["whole"]  # currently only whole brain
        for av in [False]  # currently only single target
        for p in [False, True]
    ]:
        # Skip if not graphing this model
        if not variables.allow_map(m, g, "arousal", t, s, b, p):
            continue

        # Get image paths from MRIcroGL or AFNI
        if style == "mricrogl":
            m1 = ""
            if "conjunct" in m:
                m1 = m.split("conjunct")[1]
                m = "conjunct"
            glob_tg = "av-???????" if av else "???????"  # AV both 7
            p_str = "_bi" if p else ""
            glob_path = os.path.join(
                variables.figures_mapping(),
                "mricrogl_images",
                f"images_{m}",
                f"{m}{m1}_{g}_{b}_{glob_tg}_{t}_{s}_{pr}_{tp}_*{p_str}.png",
            )
            image_paths = glob.glob(glob_path)

            # Adjust image paths for polarity case
            if not p:
                image_paths = [x for x in image_paths if "_bi.png" not in x]

        elif style == "afni":
            m1 = ""
            if "conjunct" in m:
                m1 = m.split("conjunct")[1]
                m = "conjunct"
            gtg = "av-???????" if av else "???????"  # AV both 7
            p_str = "_bi" if p else ""
            glob_path = os.path.join(
                variables.figures_mapping(),
                "afni_images",
                f"{m}",
                f"map_{m}{m1}_{b}_{g}_{gtg}_{t}_{s}_"
                + f"{pr}_{tp}{p_str}_unsalted.???.png",
            )
            image_paths = glob.glob(glob_path)

        # And if there are paths, write the pdf
        if image_paths:
            print(
                f"Generating {style} PDF for {m}{m1}, group={g}, task={t}, "
                + f"split={s}, binary={b}, av={av} polarity={p}"
            )
            _make_pdf(style, sorted(image_paths), temp_dir)
        else:
            print("Didn't find any files for:")
            print(f"\t{os.path.basename(glob_path)}")

    # Delete temporary directory of compressed images
    shutil.rmtree(temp_dir)


def _make_pdf(style: str, image_paths: list, temp_dir: str | os.PathLike):
    """Make a pdf of voxel maps for a model and task."""

    # Put sets of voxel maps in pdfs
    # Get values
    splits = os.path.basename(image_paths[0]).split(".png")[0].split("_")
    if style == "mricrogl":
        model = splits[0]
        group = splits[1]
        binary_str = splits[2]
        use_av = "av-" in splits[3]
        task = splits[4]
        split = splits[5]
        p_str = "_pol" if "_bi.png" in os.path.basename(image_paths[0]) else ""
    else:
        model = splits[1]
        group = splits[3]
        binary_str = splits[2]
        use_av = "av-" in splits[4]
        task = splits[5]
        split = splits[6]
        p_str = "_pol" if "_bi_" in os.path.basename(image_paths[0]) else ""

    # Create a PDF
    m2 = model if "conjunct" not in model else "conjunct"
    av_str = "_av" if use_av else ""
    output_pdf = os.path.join(
        variables.figures_pdfs(style, m2, group),
        f"{model}_{group}_{binary_str}_{task}_{split}{av_str}{p_str}.pdf",
    )
    if os.path.exists(output_pdf):
        print("\tOutput pdf already exists! Continuing...")
        return
    out_dir = os.path.dirname(output_pdf)
    os.makedirs(out_dir, exist_ok=True)
    c = canvas.Canvas(output_pdf, pagesize=letter)

    # Set up the page size and margins
    page_width, page_height = letter
    margin = 36  # 0.5 inch margins
    title_height = 24
    spacing = 24
    image_width = page_width - 2 * margin
    image_height = page_height - 2 * margin - title_height - spacing
    title_y = page_height - margin - title_height  # title position

    # Val mapping
    if style == "afni":
        vals = {"axi": "Axial", "cor": "Coronal", "sag": "Sagittal"}

    # Loop through images and add them to the PDF
    for idx, image_path in enumerate(image_paths):
        # Get variables for this path
        splits = os.path.basename(image_path).split(".png")[0].split("_")
        if style == "mricrogl":
            model = variables.style_model(splits[0])
            group = splits[1].capitalize().replace("Indiv", "Individual")
            target = splits[3].capitalize().replace("Av", "AV")
            task = splits[4].capitalize()
            slice_type = splits[8].capitalize()
        elif style == "afni":
            model = variables.style_model(splits[1])
            group = splits[3].capitalize().replace("Indiv", "Individual")
            target = splits[4].capitalize().replace("Av", "AV")
            task = splits[5].capitalize()
            slice_type = vals[os.path.basename(image_path).split(".")[1]]

        # Set the title
        title_line1 = f"Voxel Importance Maps ({slice_type})"
        title_line2 = f"{model}, Target = {target}, Task = {task}"
        title_fontsize = 14
        c.setFont("Helvetica-Bold", title_fontsize)
        c.drawCentredString(page_width / 2, title_y, title_line1)
        c.drawCentredString(
            page_width / 2, title_y - title_fontsize, title_line2
        )

        # Draw arrows
        c.setFont("Helvetica-Bold", 16)
        if style == "mricrogl":
            arrows = (
                "R ← → L" if slice_type in ["Axial", "Coronal"] else "R↑ L↓"
            )
            c.drawCentredString(page_width / 2, margin, arrows)

        # Add page number
        c.setFont("Helvetica-Bold", 12)
        c.drawCentredString(0.9 * page_width, margin, str(idx + 1))

        # Compress image
        image_path = _compress_image(image_path, temp_dir)

        # Finally, add image
        c.drawImage(
            image_path,
            margin,
            margin,
            width=image_width,
            height=image_height,
            preserveAspectRatio=True,
            anchor="c",
        )
        c.showPage()  # next page

    # Completed this pdf
    c.save()


def _compress_image(
    input_path: str | os.PathLike, temp_dir: str | os.PathLike
) -> str | os.PathLike:
    """Compress an image, saving to a temporary directory."""

    img = Image.open(input_path).convert("RGB")
    output_path = os.path.join(
        temp_dir, os.path.basename(input_path).split(".png")[0] + ".jpeg"
    )
    img.save(output_path, "JPEG", quality=30)

    return output_path


def map_afni():
    """Generate images from voxel maps using AFNI."""

    # Get all maps, plot unsalted versions
    overlays = glob.glob(
        os.path.join(
            variables.figures_mapping(),
            "maps",
            "*",
            "*",
            "*_unsalted.nii.gz",
        )
    )

    # Plot on this template file
    tpl_path = variables.template_path(brain_only=True)

    # Prepare values to multiprocess image generation
    vals = []
    for overlay_path in overlays:
        filename = os.path.basename(overlay_path)
        base_name = filename.replace(".nii.gz", "")
        model = (
            "conjunct" if "conjunct" in base_name else base_name.split("_")[1]
        )
        outdir = os.path.join(
            variables.figures_mapping(), "afni_images", model
        )
        os.makedirs(outdir, exist_ok=True)
        out_prefix = os.path.join(outdir, f"{base_name}")
        vals.append([tpl_path, overlay_path, out_prefix])

    # Generate all images
    with Pool(variables.cpu_num()) as pool:
        pool.starmap(_map_afni_image, vals)
    print("AFNI image generation complete!")


def _map_afni_image(
    tpl_path: str | os.PathLike,
    overlay_path: str | os.PathLike,
    out_prefix: str,
):
    """Generate an image of a voxel map using AFNI."""

    # Skip if image has already been generated
    print(f"Generating images for: {os.path.basename(out_prefix)}...")
    if os.path.exists(out_prefix + ".axi.png"):
        print("\tAlready generated images!")
        return

    # Set variables
    x_slices = "5"
    y_slices = "5"
    conjunct = "conjunct" in os.path.basename(overlay_path)
    cmap = "Reds_and_Blues_Inv" if not conjunct else "Plasma"
    polarity_vals = (
        ["-thr_olay", "0.01"]  # don't show middle vals
        if "_bi_" in overlay_path
        else []  # ["-pbar_posonly"]
    )
    if conjunct:
        polarity_vals.append("-pbar_posonly")
    # upper_bound = (
    #     "4" if "importance" in os.path.basename(overlay_path) else "1"
    # )

    # Create the command and run it
    cmd = [
        "@chauffeur_afni",
        "-ulay",
        tpl_path,
        "-olay",
        overlay_path,
        # "-func_range",
        # upper_bound, # it can dynamically set it also
        "-cbar",
        cmap,
        "-montx",
        x_slices,
        "-monty",
        y_slices,
        "-label_mode",
        "6",
        "-label_size",
        "3",
        "-left_is_left",
        "YES",
        "-set_xhairs",
        "OFF",
        "-prefix",
        out_prefix,
        "-opacity",
        "9",
        "-olay_alpha",
        "Linear",
        "-zerocolor",
        "white",
        "-label_color",
        "black",
        "-box_focus_slices",
        "AMASK_FOCUS_ULAY",
        "-pbar_saveim",
        out_prefix + "_bar",
        "-do_clean",
        "-blowup",
        "6",
    ] + polarity_vals
    subprocess.run(
        cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
    )
    print("\tGenerated images!")
