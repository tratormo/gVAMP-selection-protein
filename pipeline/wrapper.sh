#!/bin/bash
# =============================================================================
# Pipeline wrapper — unified gVAMP protein prediction pipeline
#
# Pipeline flow:
#   Step 0:   split_plink        (once per seed+bed, cached in global_data)
#   Step 0.6: build_gene_chunks  (once per seed+bed+bw, cached in global_data)
#   Per block_size:
#     Step 0.5_init: maf_groups (init)  — once per seed+bed+k_init, cached
#     Step 0.7: block_svd                — init SVD always; large SVD only offline
#     Per protein:
#       Step 1: train_test (init)        — Stage 1: the whole init BED, prior of the *_init settings
#       Per bw × thr:
#         Step 2: snp_selection           — select SNPs from init estimate
#         Per k_groups_large:
#           Step 0.5_large: maf_groups (large) — once per seed+bed+k_large, cached
#           Step 3: grp_mapping            — map mask init→large, extract+split
#           Step 3.5: per-protein SVD      — filter precomputed | compute online
#           Per probs × damping:
#             Step 4: train_test (large)   — on selected large SNPs
#
# Grid keys baked into output names:
#   est_name_init   includes ${block_size}             (via _mb${block_size})
#   bed_name_mapped inherits block_size via est_name_init
#   est_name_large  additionally includes ${k_groups_large} (via _kl${k_groups_large})
# =============================================================================

if [[ -z "$1" || ! -f "$1" ]]; then
    echo "Usage: bash wrapper.sh <config.sh>"
    echo "ERROR: Config file not provided or not found: $1"
    exit 1
fi
source "$1"
echo "Loaded config: $1"

# =============================================================================
# Defaults
# =============================================================================
use_covariates=${use_covariates:-1}
use_block_svd=${use_block_svd:-0}
online_svd=${online_svd:-0}
k_groups_init=${k_groups_init:-1}

# A config may give one block_size / k_groups_large instead of the lists.
if [[ -z "${block_sizes+x}" && -n "${block_size+x}" ]]; then
    block_sizes=("$block_size")
fi
if [[ -z "${k_groups_large_list+x}" && -n "${k_groups_large+x}" ]]; then
    k_groups_large_list=("$k_groups_large")
fi

if [[ -z "${block_sizes+x}" || ${#block_sizes[@]} -eq 0 ]]; then
    echo "ERROR: block_sizes is empty (define block_sizes=(...) in config)."
    exit 1
fi
if [[ -z "${k_groups_large_list+x}" || ${#k_groups_large_list[@]} -eq 0 ]]; then
    echo "ERROR: k_groups_large_list is empty (define k_groups_large_list=(...) in config)."
    exit 1
fi

# Convention: block_size_online tracks block_size (single grid).
# (Per-iteration block_size_online is set inside the block_size loop below.)

# SLURM reservation / exclude args
res_arg=""
if [[ -n "$reservation" ]]; then
    res_arg="--reservation=$reservation"
    echo "Using SLURM reservation: $reservation"
else
    echo "No SLURM reservation set (using default partition)"
fi
excl_arg=""
if [[ -n "$exclude_nodes" ]]; then
    excl_arg="--exclude=$exclude_nodes"
    echo "Excluding SLURM nodes: $exclude_nodes"
else
    echo "No node exclusions."
fi

# =============================================================================
# Same-BED detection
# =============================================================================
same_bed=0
if [[ "$bed_source_prefix_init" == "$bed_source_prefix_large" ]]; then
    same_bed=1
    echo ""
    echo "Init and large BEDs are identical: $bed_source_prefix_init"
    echo "Will share split / MAF / SVD outputs between init and large."

    if [[ "$channels_per_snp_init" != "$channels_per_snp_large" ]]; then
        echo "FATAL: same_bed=1 but channels_per_snp_init ($channels_per_snp_init) "
        echo "       != channels_per_snp_large ($channels_per_snp_large). "
        echo "       Cannot share MAF group files across different channel encodings."
        exit 1
    fi

    # Auto-restrict k_groups_large grid to {k_groups_init} when sharing BEDs.
    if [[ ${#k_groups_large_list[@]} -ne 1 || "${k_groups_large_list[0]}" != "$k_groups_init" ]]; then
        echo "  same_bed=1: auto-restricting k_groups_large_list to (${k_groups_init})"
        echo "             (was: ${k_groups_large_list[*]}) — MAF groups must match across init/large."
        k_groups_large_list=("$k_groups_init")
    fi
fi

# =============================================================================
# Derived paths (block_size / k_groups_large independent)
# =============================================================================
bed_name_base_init=$(basename $bed_source_prefix_init)
bed_name_base_large=$(basename $bed_source_prefix_large)

split_py=${script_dir}/split_plink.py
split_slurm=${script_dir}/split_plink.sh
maf_groups_py=${script_dir}/maf_groups.py
maf_groups_sh=${script_dir}/maf_groups.sh
build_chunks_script=${script_dir}/build_gene_chunks.py
build_chunks_slurm=${script_dir}/build_gene_chunks.sh
selection_script=${script_dir}/snp_selection.sh
selection_py=${script_dir}/snp_selection_gtf.py
grp_mapping_script=${script_dir}/grp_mapping.sh
grp_mapping_py=${script_dir}/grp_mapping.py
mapping_py=${script_dir}/mapping.py
train_test_script=${script_dir}/train_test.sh

global_data_dir_init=${storage_path}/global_data/${seed}/${bed_name_base_init}
global_data_dir_large=${storage_path}/global_data/${seed}/${bed_name_base_large}

run_data_dir=${storage_path}/runs/${run_name}_data
run_logs_dir=${storage_path}/runs/${run_name}_logs
per_protein_dir=${storage_path}/per_protein

phen_out_dir=${run_data_dir}/phen
cov_out_dir=${run_data_dir}/cov

meta_file=${global_data_dir_init}/seed${seed}_split_meta.sh
ids_train=${global_data_dir_init}/seed${seed}_train.ids
ids_test=${global_data_dir_init}/seed${seed}_test.ids
ids_val=${global_data_dir_init}/seed${seed}_val.ids

sparse_bim_base=${global_data_dir_init}/${bed_name_base_init}_train.bim

# Init MAF group dir/file (k_groups_init is fixed)
grp_subdir_init=${global_data_dir_init}/k${k_groups_init}
grp_file_init=${grp_subdir_init}/${bed_name_base_init}.grp

cov_name_train=${run_name}_train
cov_name_test=${run_name}_test
cov_name_val=${run_name}_val

# =============================================================================
# Validation
# =============================================================================
required_vars="script_dir binfile_init binfile_large storage_path \
               bed_source_prefix_init bed_source_prefix_large \
               bed_source_prefix_init_orig bed_source_prefix_large_orig \
               phen_source_dir gtf_file"
if [[ "$use_covariates" == "1" ]]; then
    required_vars="$required_vars cov_base_file C"
fi

for _var_name in $required_vars; do
    eval _val="\$$_var_name"
    if [[ -z "$_val" ]]; then
        echo "ERROR: Required config variable '$_var_name' is not set"
        exit 1
    fi
done

if [[ ! -f "$gtf_file" ]]; then
    echo "ERROR: gtf_file not found: $gtf_file"
    exit 1
fi

# =============================================================================
# Env-var fragments for covariate handling
# =============================================================================
cov_env=",use_covariates=${use_covariates}"
if [[ "$use_covariates" == "1" ]]; then
    cov_env="${cov_env},cov_file_loc=${cov_out_dir},cov_name_train=${cov_name_train},cov_name_test=${cov_name_test},cov_name_val=${cov_name_val},C=${C}"
fi

split_cov_env=",use_covariates=${use_covariates}"
if [[ "$use_covariates" == "1" ]]; then
    split_cov_env="${split_cov_env},cov_file=${cov_base_file},cov_out_dir=${cov_out_dir}"
fi

# =============================================================================
# Print configuration
# =============================================================================
echo "========================================================"
echo "Starting pipeline at $(date)"
echo "========================================================"
echo "Run name:            $run_name"
echo "Seed:                $seed"
echo "Storage:             $storage_path"
echo "Global data init:    $global_data_dir_init"
echo "Global data large:   $global_data_dir_large"
echo "Run data:            $run_data_dir"
echo "Run logs:            $run_logs_dir"
echo "Proteins:            ${#proteins[@]} total"
echo "Split:               test=$n_test, val=$n_val, seed=$seed"
echo "Source init:         $bed_source_prefix_init"
echo "Source large:        $bed_source_prefix_large"
echo "Same BED:            $same_bed"
echo "Init:                iters=$iterations_init, ntasks=$ntasks_init"
echo "Large:               iters=$iterations_large, ntasks=$ntasks_large"
echo "Prior (init):        $prior_distribution_init"
echo "Prior (large):       $prior_distribution_large"
echo "use_covariates:      $use_covariates"
if [[ "$use_covariates" == "1" ]]; then
    echo "  cov_base_file:     $cov_base_file"
    echo "  C:                 $C"
fi
echo "use_block_svd:       $use_block_svd"
echo "online_svd:          $online_svd"
echo "k_groups_init:       $k_groups_init  (fixed)"
echo "block_sizes grid:    ${block_sizes[*]}"
echo "k_groups_large grid: ${k_groups_large_list[*]}"
echo "Probs grid:          ${#probs_list[@]} setting(s)"
for _p in "${probs_list[@]}"; do
    echo "  $(echo $_p | tr ';' ',')"
done
echo "MAF groups:          channels_per_snp_init=$channels_per_snp_init, channels_per_snp_large=$channels_per_snp_large"
echo "bw grid:             ${bandwidths[*]}"
echo "thr grid:            ${thresholds[*]}"
echo "========================================================"

mkdir -p "$global_data_dir_init" "$global_data_dir_large" \
         "$grp_subdir_init" \
         "$run_data_dir" "$run_logs_dir" \
         "$phen_out_dir" "$cov_out_dir" "$per_protein_dir"

# =============================================================================
# Step 0: Train/Test/Val Split   (block_size / k_groups_large independent)
# =============================================================================
echo ""
echo "Step 0: Train/Test/Val split..."

bed_check_file="${global_data_dir_init}/${bed_name_base_init}_train.bed"
ids_check_file="${ids_train}"

all_global_cached=1
for _f in "$bed_check_file" "$ids_check_file"; do
    if [[ ! -f "$_f" ]]; then
        all_global_cached=0
        break
    fi
done

if [[ "$all_global_cached" == "1" ]]; then
    echo "  BED + IDs files found in global_data — will skip BED split."
    skip_bed_split=1
else
    echo "  No cached BED files — will run full split."
    skip_bed_split=0
fi

JOB_SPLIT=$(sbatch --parsable  $res_arg $excl_arg --mem=${split_mem:-32gb} --time=${split_time:-02:00:00} \
    --output=${global_data_dir_init}/split_${run_name}_%j.log \
    --error=${global_data_dir_init}/split_${run_name}_%j.err \
    --export=NONE,GVAMP_SITE_ENV=$GVAMP_SITE_ENV,GVAMP_PATHS=$GVAMP_PATHS,run_name=$run_name,bed_prefixes="$bed_source_prefix_init",bed_out_dir=$global_data_dir_init,phen_dir=$phen_source_dir,phen_out_dir=$phen_out_dir,proteins="${proteins[*]}",n_test=$n_test,n_val=$n_val,seed=$seed,script_path=$split_py,skip_bed_split=$skip_bed_split${split_cov_env} \
    "$split_slurm")

if [ $? -ne 0 ]; then
    echo "ERROR: Split job submission failed."
    exit 1
fi
echo "  Split submitted (Job ID: $JOB_SPLIT)"

# =============================================================================
# Step 0.5_init: Init MAF group file   (k_groups_init independent of grid)
# With use_block_svd=1 and k_groups_init > 0 the solver is given the block-based
# group file of Step 0.7 instead of this one (see init_grp_file in Step 1).
# =============================================================================
echo ""
echo "Step 0.5_init: Init MAF group file generation..."

if [[ -f "$grp_file_init" ]]; then
    echo "  Init .grp found — skipping."
    JOB_MAF_INIT=$JOB_SPLIT
else
    JOB_MAF_INIT=$(sbatch --parsable  $res_arg $excl_arg --mem=${maf_groups_mem:-320gb} --time=${maf_groups_time:-6:00:00} --cpus-per-task=${maf_groups_cpus:-40} \
        --dependency=afterok:$JOB_SPLIT \
        --output=${global_data_dir_init}/maf_groups_%j.log \
        --error=${global_data_dir_init}/maf_groups_%j.err \
        --export=NONE,GVAMP_SITE_ENV=$GVAMP_SITE_ENV,GVAMP_PATHS=$GVAMP_PATHS,beds="$bed_source_prefix_init",original_beds="$bed_source_prefix_init_orig",ids_train=$ids_train,k=$k_groups_init,channels_per_snp=$channels_per_snp_init,out_dir=$grp_subdir_init,script_path=$maf_groups_py \
        "$maf_groups_sh")

    if [ $? -ne 0 ]; then
        echo "ERROR: maf_groups (init) job submission failed."
        exit 1
    fi
    echo "  Init MAF groups submitted (Job ID: $JOB_MAF_INIT)"
fi

# =============================================================================
# Step 0.6: Build GTF gene chunk files   (block_size / k_groups_large independent)
# =============================================================================
echo ""
echo "Step 0.6: Building GTF gene chunk files..."

declare -A JOB_CHUNKS

for bw in "${bandwidths[@]}"; do
    chunks_file="${global_data_dir_init}/gene_chunks_delta${bw}kb.pkl"

    if [[ -f "$chunks_file" ]]; then
        echo "  bw=${bw}kb: chunks already exist, skipping."
        JOB_CHUNKS[$bw]=""
        continue
    fi

    JOB_CHUNKS[$bw]=$(sbatch --parsable  $res_arg $excl_arg --mem=${chunks_mem:-32gb} --time=${chunks_time:-01:00:00} \
        --dependency=afterok:$JOB_SPLIT \
        --job-name="build_chunks_bw${bw}kb" \
        --output=${global_data_dir_init}/build_chunks_bw${bw}kb_%j.log \
        --error=${global_data_dir_init}/build_chunks_bw${bw}kb_%j.err \
        --export=NONE,GVAMP_SITE_ENV=$GVAMP_SITE_ENV,GVAMP_PATHS=$GVAMP_PATHS,gtf_file=${gtf_file},bim_file=${sparse_bim_base},delta_kb=${bw},output=${chunks_file},script_path=${build_chunks_script} \
        "$build_chunks_slurm")

    if [ $? -ne 0 ]; then
        echo "ERROR: build_gene_chunks submission failed for bw=${bw}kb."
        exit 1
    fi

    echo "  bw=${bw}kb: chunks submitted (Job ID: ${JOB_CHUNKS[$bw]})"
done

# =============================================================================
# Cache for large MAF jobs (one per k_groups_large value, submitted lazily
# inside the inner loop). Keyed by k_groups_large.
# =============================================================================
declare -A JOB_MAF_LARGE_CACHE

# =============================================================================
# Outer loop: block_size
# =============================================================================
for block_size in "${block_sizes[@]}"; do

    # Convention: block_size_online tracks block_size.
    block_size_online=$block_size

    echo ""
    echo "########################################################"
    echo "# block_size = ${block_size}  (block_size_online = ${block_size_online})"
    echo "########################################################"

    # ---- block_size-keyed paths ----
    svd_file_init=${svd_cache_dir}/block_svd_${bed_name_base_init}_mb${block_size}.bin
    svd_file_large=${svd_cache_dir}/block_svd_${bed_name_base_large}_mb${block_size}.bin

    init_block_grp_file=""
    if [[ "$use_block_svd" == "1" && "$k_groups_init" -gt 0 ]]; then
        init_block_grp_file="${svd_cache_dir}/blockgrp_${bed_name_base_init}_mb${block_size}_k${k_groups_init}.grp"
    fi
    init_block_grp_env=""
    if [[ -n "$init_block_grp_file" ]]; then
        init_block_grp_env=",k_groups=${k_groups_init},grp_output_file=${init_block_grp_file},pipeline_svd_dir=${pipeline_svd_dir}"
    fi

    # =========================================================================
    # Step 0.7: Block SVD preprocessing   (cached per block_size)
    # =========================================================================
    echo ""
    echo "Step 0.7: Block SVD preprocessing (block_size=${block_size})..."

    JOB_SVD_INIT=""
    JOB_SVD_LARGE=""

    if [[ "$use_block_svd" == "1" ]]; then
        mkdir -p "$svd_cache_dir"

        # ---- Init SVD ----
        if [[ -f "$svd_file_init" ]]; then
            echo "  Init SVD found — skipping: $svd_file_init"
        else
            N_init_full=$(wc -l < ${bed_full_init}.fam)
            Mt_init_full=$(wc -l < ${bed_full_init}.bim)
            echo "  Submitting init SVD: N=$N_init_full, Mt=$Mt_init_full, block_size=$block_size"

            JOB_SVD_INIT=$(sbatch --parsable  $res_arg $excl_arg \
                --job-name="svd_init_${bed_name_base_init}_mb${block_size}" \
                --ntasks=$svd_ntasks \
                --mem-per-cpu=$svd_mem_per_cpu \
                --time=$svd_time_init \
                --output=${svd_cache_dir}/svd_init_mb${block_size}_%j.log \
                --export=NONE,GVAMP_SITE_ENV=$GVAMP_SITE_ENV,GVAMP_PATHS=$GVAMP_PATHS,binfile=$binfile_svd,bed_file=${bed_full_init}.bed,bim_file=${bed_full_init}.bim,N=$N_init_full,Mt=$Mt_init_full,block_size=$block_size,output_file=$svd_file_init,ridge_eps=$ridge_eps${init_block_grp_env} \
                "$compute_block_svd_script")

            if [ $? -ne 0 ]; then
                echo "ERROR: Init SVD job submission failed"
                exit 1
            fi
            echo "    Job ID: $JOB_SVD_INIT"
        fi

        # Synthesize init block-group file if SVD is cached but .grp is missing
        # (e.g. k_groups_init changed since SVD was first computed).
        if [[ -n "$init_block_grp_file" && -f "$svd_file_init" && ! -f "$init_block_grp_file" ]]; then
            echo "  Synthesizing init block-group file (SVD cached, .grp missing)..."
            python3 ${pipeline_svd_dir}/make_block_groups.py \
                --svd-file "$svd_file_init" \
                --k-groups "$k_groups_init" \
                --output   "$init_block_grp_file"
        fi

        # ---- Large SVD (offline mode only) ----
        if [[ "$online_svd" == "1" ]]; then
            echo "  online_svd=1: skipping global large SVD (will be computed per-protein in Step 3.5)"
        elif [[ "$same_bed" == "1" ]]; then
            echo "  same_bed=1: reusing init SVD for large (no separate job)."
            JOB_SVD_LARGE=$JOB_SVD_INIT
        elif [[ -f "$svd_file_large" ]]; then
            echo "  Large SVD found — skipping: $svd_file_large"
        else
            N_large_full=$(wc -l < ${bed_full_large}.fam)
            Mt_large_full=$(wc -l < ${bed_full_large}.bim)
            echo "  Submitting large SVD: N=$N_large_full, Mt=$Mt_large_full, block_size=$block_size"

            JOB_SVD_LARGE=$(sbatch --parsable  $res_arg $excl_arg \
                --job-name="svd_large_${bed_name_base_large}_mb${block_size}" \
                --ntasks=$svd_ntasks \
                --mem-per-cpu=$svd_mem_per_cpu \
                --time=$svd_time_large \
                --output=${svd_cache_dir}/svd_large_mb${block_size}_%j.log \
                --export=NONE,GVAMP_SITE_ENV=$GVAMP_SITE_ENV,GVAMP_PATHS=$GVAMP_PATHS,binfile=$binfile_svd,bed_file=${bed_full_large}.bed,bim_file=${bed_full_large}.bim,N=$N_large_full,Mt=$Mt_large_full,block_size=$block_size,output_file=$svd_file_large,ridge_eps=$ridge_eps \
                "$compute_block_svd_script")

            if [ $? -ne 0 ]; then
                echo "ERROR: Large SVD job submission failed"
                exit 1
            fi
            echo "    Job ID: $JOB_SVD_LARGE"
        fi
    else
        echo "  Block SVD disabled (use_block_svd=0). Skipping."
    fi

    # =========================================================================
    # Loop over proteins
    # =========================================================================
    for protein in "${proteins[@]}"; do

        echo ""
        echo "========================================================"
        echo "Processing protein: $protein  (block_size=${block_size})"
        echo "========================================================"

        protein_data_dir=${run_data_dir}/${protein}
        init_est_dir=${protein_data_dir}/init_est
        intermediates_dir=${protein_data_dir}/intermediates
        iterates_dir=${protein_data_dir}/iterates
        protein_log_dir=${run_logs_dir}/${protein}

        mkdir -p "$init_est_dir" "$intermediates_dir" "$iterates_dir" "$protein_log_dir"

        mkdir -p "${per_protein_dir}/${protein}"
        ln -sfn "../../runs/${run_name}_logs/${protein}" "${per_protein_dir}/${protein}/${run_name}"

        phen_name_train=${protein}_${run_name}_train
        phen_name_test=${protein}_${run_name}_test
        phen_name_val=${protein}_${run_name}_val

        # =====================================================================
        # Step 1: Init  (tag with block_size so different grid points don't collide)
        # =====================================================================
        est_name_init="x1_hat_${bed_name_base_init}_mb${block_size}"

        echo ""
        echo "  Submitting Step 1: Init (ntasks=$ntasks_init, est_name=${est_name_init})..."

        init_dep="afterok:$JOB_MAF_INIT"
        if [[ "$use_block_svd" == "1" && -n "$JOB_SVD_INIT" ]]; then
            init_dep="${init_dep}:${JOB_SVD_INIT}"
        fi

        init_svd_arg=""
        if [[ "$use_block_svd" == "1" ]]; then
            init_svd_arg=",svd_file=${svd_file_init}"
        fi

        # Pick group file: block-based if k_groups_init > 0, else MAF-based.
        # k_groups will be overridden at runtime by train_test.sh from the .K sidecar.
        init_grp_file=${init_block_grp_file:-$grp_file_init}

        JOB_INIT=$(sbatch --parsable  $res_arg $excl_arg \
            --job-name="${protein}_mb${block_size}_init" \
            --ntasks=$ntasks_init \
            --mem-per-cpu=$mem_per_cpu_init \
            --time=$time_init \
            --dependency=$init_dep \
            --output=${protein_log_dir}/init_mb${block_size}_%j.log \
            --export=NONE,GVAMP_SITE_ENV=$GVAMP_SITE_ENV,GVAMP_PATHS=$GVAMP_PATHS,UCX_NET_DEVICES=all,binfile=$binfile_init,learn_vars=$learn_vars_init,rescale_iterate=$rescale_iterate_init,bed_name=$bed_name_base_init,bed_file_loc=$global_data_dir_init,phen_file_loc=$phen_out_dir,phen_name_train=$phen_name_train,phen_name_test=$phen_name_test,phen_name_val=$phen_name_val,meta_file=$meta_file,out_dir=$init_est_dir,log_dir=$protein_log_dir,iterations=$iterations_init,est_name=$est_name_init,grp_file=$init_grp_file,k_groups=$k_groups_init,prior_distribution=$prior_distribution_init,probs=$probs_init,vars=$vars_init,rho=$rho_init,rho_EM=$rho_EM_init,use_lmmse_damp=$use_lmmse_damp_init${cov_env}${init_svd_arg} \
            "$train_test_script")

        if [ $? -ne 0 ]; then
            echo "ERROR: Init job submission failed for $protein"
            exit 1
        fi
        echo "    Job ID: ${JOB_INIT}"

        # =====================================================================
        # Loop: bw × thr
        # =====================================================================
        for bw in "${bandwidths[@]}"; do
            for thr in "${thresholds[@]}"; do
                thr_str=$(echo "$thr" | tr '.' 'p')

                gtf_chunks_file="${global_data_dir_init}/gene_chunks_delta${bw}kb.pkl"
                mask_file="${intermediates_dir}/${est_name_init}_bw${bw}_thr${thr_str}_mask.txt"
                bed_name_mapped="${est_name_init}_bw${bw}_thr${thr_str}_mask_mapped"
                grp_file_mapped=${intermediates_dir}/${bed_name_mapped}_train.grp

                echo ""
                echo "  --------------------------------------------------------"
                echo "    block_size=$block_size, bw=$bw, thr=$thr"
                echo "  --------------------------------------------------------"

                # =============================================================
                # Step 2: SNP selection   (only depends on init estimate)
                # =============================================================
                echo "    Submitting Step 2: SNP selection..."

                if [[ -n "${JOB_CHUNKS[$bw]}" ]]; then
                    sel_dep="afterok:${JOB_INIT}:${JOB_CHUNKS[$bw]}"
                else
                    sel_dep="afterok:${JOB_INIT}"
                fi

                JOB_SELECTION=$(sbatch --parsable  $res_arg $excl_arg --mem=${selection_mem:-16gb} --time=${selection_time:-01:00:00} \
                    --job-name="${protein}_mb${block_size}_bw${bw}_thr${thr_str}_sel" \
                    --dependency=$sel_dep \
                    --output=${protein_log_dir}/selection_mb${block_size}_bw${bw}_thr${thr_str}_%j.log \
                    --export=NONE,GVAMP_SITE_ENV=$GVAMP_SITE_ENV,GVAMP_PATHS=$GVAMP_PATHS,select_script=$selection_py,bandwidth=$bw,threshold=$thr,init_est_dir=$init_est_dir,est_name_init=$est_name_init,out_dir=$intermediates_dir,log_dir=$protein_log_dir,gtf_chunks_file=$gtf_chunks_file \
                    "$selection_script")

                if [ $? -ne 0 ]; then
                    echo "ERROR: Selection job submission failed"
                    exit 1
                fi
                echo "      Job ID: $JOB_SELECTION"

                # =============================================================
                # Inner loop: k_groups_large
                # =============================================================
                for k_groups_large in "${k_groups_large_list[@]}"; do

                    echo ""
                    echo "      ----- k_groups_large=${k_groups_large} -----"

                    # ---- k_groups_large-keyed large MAF paths ----
                    grp_subdir_large=${global_data_dir_large}/k${k_groups_large}
                    grp_file_large=${grp_subdir_large}/${bed_name_base_large}.grp

                    mkdir -p "$grp_subdir_large"

                    # ---- Step 0.5_large: Large MAF group file (cached per k) ----
                    if [[ "$same_bed" == "1" ]]; then
                        # MAF group file is shared with init; auto-restrict
                        # above guarantees k_groups_large == k_groups_init.
                        JOB_MAF_LARGE=$JOB_MAF_INIT
                        grp_file_large=$grp_file_init
                    elif [[ -n "${JOB_MAF_LARGE_CACHE[$k_groups_large]+x}" ]]; then
                        # Already submitted (or skipped) earlier in this run.
                        JOB_MAF_LARGE=${JOB_MAF_LARGE_CACHE[$k_groups_large]}
                    elif [[ -f "$grp_file_large" ]]; then
                        echo "      Large .grp found (k=${k_groups_large}) — skipping."
                        JOB_MAF_LARGE=$JOB_SPLIT
                        JOB_MAF_LARGE_CACHE[$k_groups_large]=$JOB_MAF_LARGE
                    else
                        echo "      Submitting large MAF groups for k=${k_groups_large}..."
                        JOB_MAF_LARGE=$(sbatch --parsable  $res_arg $excl_arg --mem=${maf_groups_mem:-320gb} --time=${maf_groups_time:-6:00:00} --cpus-per-task=${maf_groups_cpus:-40} \
                            --dependency=afterok:$JOB_SPLIT \
                            --job-name="maf_large_k${k_groups_large}" \
                            --output=${global_data_dir_large}/maf_groups_k${k_groups_large}_%j.log \
                            --error=${global_data_dir_large}/maf_groups_k${k_groups_large}_%j.err \
                            --export=NONE,GVAMP_SITE_ENV=$GVAMP_SITE_ENV,GVAMP_PATHS=$GVAMP_PATHS,beds="$bed_source_prefix_large",original_beds="$bed_source_prefix_large_orig",ids_train=$ids_train,k=$k_groups_large,channels_per_snp=$channels_per_snp_large,out_dir=$grp_subdir_large,script_path=$maf_groups_py \
                            "$maf_groups_sh")

                        if [ $? -ne 0 ]; then
                            echo "ERROR: maf_groups (large, k=${k_groups_large}) submission failed."
                            exit 1
                        fi
                        echo "        Job ID: $JOB_MAF_LARGE"
                        JOB_MAF_LARGE_CACHE[$k_groups_large]=$JOB_MAF_LARGE
                    fi

                    # =========================================================
                    # Step 3: Group mapping + large extract+split
                    # =========================================================
                    echo "      Submitting Step 3: Group mapping + extract+split..."

                    grpmap_dep="afterok:${JOB_SELECTION}:${JOB_MAF_LARGE}"
                    if [[ "$use_block_svd" == "1" && "$online_svd" == "0" && -n "$JOB_SVD_LARGE" ]]; then
                        grpmap_dep="${grpmap_dep}:${JOB_SVD_LARGE}"
                    fi

                    grpmap_svd_env=""
                    selected_blocks_file=""
                    if [[ "$use_block_svd" == "1" && "$online_svd" == "0" ]]; then
                        # Selected-blocks file lives per-(protein, bw, thr, k_large, block_size).
                        # bed_name_mapped already encodes block_size (via est_name_init);
                        # we additionally tag with k_large so different k values don't collide.
                        selected_blocks_file="${intermediates_dir}/${bed_name_mapped}_kl${k_groups_large}_selected_blocks.txt"
                        grpmap_svd_env=",svd_file=${svd_file_large},selected_blocks_out=${selected_blocks_file}"
                    fi

                    JOB_GRP_MAP=$(sbatch --parsable  $res_arg $excl_arg --mem=${grpmap_mem:-64gb} --time=${grpmap_time:-02:00:00} \
                        --job-name="${protein}_mb${block_size}_bw${bw}_thr${thr_str}_kl${k_groups_large}_grpmap" \
                        --dependency=$grpmap_dep \
                        --output=${protein_log_dir}/grp_map_mb${block_size}_bw${bw}_thr${thr_str}_kl${k_groups_large}_%j.log \
                        --export=NONE,GVAMP_SITE_ENV=$GVAMP_SITE_ENV,GVAMP_PATHS=$GVAMP_PATHS,map_script=$mapping_py,extract_script=$grp_mapping_py,input_grp_file=$mask_file,sparse_bim=$sparse_bim_base,dense_bim=${bed_source_prefix_large}.bim,out_dir=$intermediates_dir,dense_bed_prefix=$bed_source_prefix_large,ids_train=$ids_train,ids_test=$ids_test,ids_val=$ids_val,log_dir=$protein_log_dir,grp_file_dense=$grp_file_large,k_groups=$k_groups_large${grpmap_svd_env} \
                        "$grp_mapping_script")

                    if [ $? -ne 0 ]; then
                        echo "ERROR: Group mapping job submission failed"
                        exit 1
                    fi
                    echo "        Job ID: $JOB_GRP_MAP"

                    # =========================================================
                    # Step 3.5: Per-protein block SVD
                    # =========================================================
                    JOB_FILTER_SVD=""
                    filtered_svd_file=""

                    pp_block_grp_file=""
                    pp_block_grp_env=""
                    if [[ "$use_block_svd" == "1" && "$k_groups_large" -gt 0 ]]; then
                        if [[ "$online_svd" == "1" ]]; then
                            pp_block_grp_file="${intermediates_dir}/blockgrp_${bed_name_mapped}_mb${block_size_online}_k${k_groups_large}.grp"
                        else
                            pp_block_grp_file="${intermediates_dir}/blockgrp_${bed_name_mapped}_mb${block_size}_k${k_groups_large}.grp"
                        fi
                        pp_block_grp_env=",k_groups=${k_groups_large},grp_output_file=${pp_block_grp_file},pipeline_svd_dir=${pipeline_svd_dir}"
                    fi

                    if [[ "$use_block_svd" == "1" ]]; then
                        if [[ "$online_svd" == "0" ]]; then
                            # ---- OFFLINE ----
                            filtered_svd_file="${intermediates_dir}/block_svd_${bed_name_mapped}_kl${k_groups_large}_mb${block_size}.bin"
                            filtered_bim="${intermediates_dir}/${bed_name_mapped}_train.bim"

                            echo "      Submitting Step 3.5 (offline): filter_block_svd..."
                            JOB_FILTER_SVD=$(sbatch --parsable  $res_arg $excl_arg \
                                --job-name="${protein}_mb${block_size}_bw${bw}_thr${thr_str}_kl${k_groups_large}_filtsvd" \
                                --dependency=afterok:$JOB_GRP_MAP \
                                --mem-per-cpu=$filter_svd_mem_per_cpu \
                                --time=$filter_svd_time \
                                --output=${protein_log_dir}/filter_svd_mb${block_size}_bw${bw}_thr${thr_str}_kl${k_groups_large}_%j.log \
                                --export=NONE,GVAMP_SITE_ENV=$GVAMP_SITE_ENV,GVAMP_PATHS=$GVAMP_PATHS,filter_script=${filter_block_svd_py},full_svd=${svd_file_large},selected_blocks_file=${selected_blocks_file},full_bim=${bed_source_prefix_large}.bim,filtered_bim=${filtered_bim},output_file=${filtered_svd_file}${pp_block_grp_env} \
                                "$filter_block_svd_script")
                            if [ $? -ne 0 ]; then
                                echo "ERROR: Filter SVD job submission failed"
                                exit 1
                            fi
                            echo "        Job ID: $JOB_FILTER_SVD"
                        else
                            # ---- ONLINE ----
                            per_protein_bed_prefix="${intermediates_dir}/${bed_name_mapped}_train"
                            filtered_svd_file="${intermediates_dir}/block_svd_${bed_name_mapped}_kl${k_groups_large}_mb${block_size_online}.bin"

                            echo "      Submitting Step 3.5 (online): per-protein SVD on extracted BED..."
                            JOB_FILTER_SVD=$(sbatch --parsable  $res_arg $excl_arg \
                                --job-name="${protein}_mb${block_size}_bw${bw}_thr${thr_str}_kl${k_groups_large}_svdprot" \
                                --ntasks=$svd_ntasks \
                                --mem-per-cpu=$svd_mem_per_cpu \
                                --time=$svd_time_large \
                                --dependency=afterok:$JOB_GRP_MAP \
                                --output=${protein_log_dir}/svd_protein_mb${block_size}_bw${bw}_thr${thr_str}_kl${k_groups_large}_%j.log \
                                --export=NONE,GVAMP_SITE_ENV=$GVAMP_SITE_ENV,GVAMP_PATHS=$GVAMP_PATHS,binfile=$binfile_svd,bed_file=${per_protein_bed_prefix}.bed,bim_file=${per_protein_bed_prefix}.bim,N=0,Mt=0,block_size=$block_size_online,output_file=$filtered_svd_file,ridge_eps=$ridge_eps,regenerate=1${pp_block_grp_env} \
                                "$compute_block_svd_script")
                            if [ $? -ne 0 ]; then
                                echo "ERROR: Per-protein SVD job submission failed"
                                exit 1
                            fi
                            echo "        Job ID: $JOB_FILTER_SVD"
                        fi
                    fi

                    # =========================================================
                    # Loop: probs × damping × rho
                    # =========================================================
                    for probs in "${probs_list[@]}"; do
                        probs_tag=$(echo "$probs" | cut -d';' -f1 | tr '.' 'p')
                        probs_display=$(echo "$probs" | tr ';' ',')

                        for use_lmmse_damp in "${use_lmmse_damps[@]}"; do
                            for i_rho in "${!rhos[@]}"; do
                                rho=${rhos[$i_rho]}
                                rho_EM=${rhos_EM}
                                rho_str=$(echo "$rho" | tr '.' 'p')

                                job_tag="${protein}_mb${block_size}_kl${k_groups_large}_pr${probs_tag}_bw${bw}_thr${thr_str}_lmmse${use_lmmse_damp}_r${rho_str}"
                                est_name_large="x1_hat_${bed_name_mapped}_kl${k_groups_large}_pr${probs_tag}_lmmse${use_lmmse_damp}_r${rho_str}"

                                echo ""
                                echo "      probs=$probs_display, lmmse=$use_lmmse_damp, rho=$rho"

                                # =========================================
                                # Step 4: Train/test on selected large BED
                                # =========================================
                                echo "      Submitting Step 4: train_test (large)..."

                                if [[ "$use_block_svd" == "1" ]]; then
                                    large_dep="afterok:${JOB_FILTER_SVD}"
                                else
                                    large_dep="afterok:${JOB_GRP_MAP}"
                                fi

                                large_svd_arg=""
                                if [[ "$use_block_svd" == "1" ]]; then
                                    large_svd_arg=",svd_file=${filtered_svd_file}"
                                fi

                                # Pick group file: block-based if k_groups_large > 0, else MAF-based.
                                large_grp_file=${pp_block_grp_file:-$grp_file_mapped}

                                JOB_TRAIN_LARGE=$(sbatch --parsable  $res_arg $excl_arg \
                                    --job-name="${job_tag}_large" \
                                    --ntasks=$ntasks_large \
                                    --mem-per-cpu=$mem_per_cpu_large \
                                    --time=$time_large \
                                    --dependency=$large_dep \
                                    --output=${protein_log_dir}/train_large_mb${block_size}_bw${bw}_thr${thr_str}_kl${k_groups_large}_lmmse${use_lmmse_damp}_r${rho_str}_pr${probs_tag}_%j.log \
                                    --export=NONE,GVAMP_SITE_ENV=$GVAMP_SITE_ENV,GVAMP_PATHS=$GVAMP_PATHS,UCX_NET_DEVICES=all,binfile=$binfile_large,learn_vars=$learn_vars,rescale_iterate=$rescale_iterate,bed_name=$bed_name_mapped,bed_file_loc=$intermediates_dir,phen_file_loc=$phen_out_dir,phen_name_train=$phen_name_train,phen_name_test=$phen_name_test,phen_name_val=$phen_name_val,meta_file=$meta_file,out_dir=$iterates_dir,log_dir=$protein_log_dir,iterations=$iterations_large,probs=$probs,prior_distribution=$prior_distribution_large,est_name=$est_name_large,grp_file=$large_grp_file,k_groups=$k_groups_large,vars=$vars_large,rho=$rho,rho_EM=$rho_EM,use_lmmse_damp=$use_lmmse_damp${cov_env}${large_svd_arg} \
                                    "$train_test_script")

                                if [ $? -ne 0 ]; then
                                    echo "ERROR: Large train job submission failed"
                                    exit 1
                                fi
                                echo "        Job ID: $JOB_TRAIN_LARGE"
                            done  # rho
                        done  # use_lmmse_damp
                    done  # probs

                done  # k_groups_large

            done  # thr
        done  # bw

    done  # protein

done  # block_size

echo ""
echo "========================================================"
echo "All jobs submitted at $(date)"
echo "========================================================"
