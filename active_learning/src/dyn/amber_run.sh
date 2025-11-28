#!/bin/bash

#PBS -N ani2x_al

# ============================================================================
# GPU configuration (if you run with `pmemd.cuda`)
# Choose the one you want (comment the other)
# 
# ----------------------
# production_gpu6 config
# #PBS -q production_gpu6
# #PBS -l select=1:ngpus=1:ncpus=6:mem=60g
# ----------------------

# ----------------------
# production_gpu3 config
# #PBS -q production_gpu3
# #PBS -l select=1:ngpus=1:ncpus=3:mem=30g
# ----------------------
# ============================================================================

# ============================================================================
# CPU configuration (if you run with `sander`)
#
# --------------------
#PBS -q production_amd
#PBS -l nodes=1:ppn=32
# --------------------
# ============================================================================

# Exit at first error
set -e

cat $PBS_NODEFILE > $PBS_O_WORKDIR/pbs_nodefile

export PLUMED_ROOT="/home/p.mazzeo/software/plumed/plumed-2.9.0_amd_mpi/src/"
export PLUMED_VIMPATH="$plumed_root/lib/plumed/vim"
export PATH="$plumed_root/bin:$PATH"
export LD_LIBRARY_PATH="$PLUMED_ROOT/lib/:$LD_LIBRARY_PATH"

export PLUMED_KERNEL="$PLUMED_ROOT/lib/libplumedKernel.so"
#export path="$plumed_root/patches:$path"
export PLUMED_NUM_THREADS=4

export AMBERHOME="/home/p.mazzeo/software/amber22_mpi"
source ${AMBERHOME}/amber.sh

module load compiler/2023.1.0
module load mpi/2021.9.0

# ============================================================================
# SCRIPT OPTIONS
# ============================================================================
# name of the folder where the script resides
# SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
PRMTOP="$PBS_O_WORKDIR/LUT_new.parm7"                 # path to prmtop
INPCRD="$PBS_O_WORKDIR/lutein"                        # path to initial coords/veloc. (assumed .rst)
INPDIR="$PBS_O_WORKDIR"                      # path to folder with input (AMBER .in) files
WORKDIR_NAME=`basename $PBS_O_WORKDIR`
WORKDIR="/local/$USER/amber/$WORKDIR_NAME"
JOBNAME="prod"
LOG="logbook"
USE_GPU=false                                      # true if you want to run on GPU, false otherwise

# Use only when calling "mdrun"
START=1
STOP=2

source $HOME/software/miniconda3/etc/profile.d/conda.sh
conda activate torch-jax #torchani

#nohup ml-server --workdir $WORKDIR --logfile $WORKDIR/log.log --model_vac model_vac_gs_nma --model_env model_env_gs_nma &
nohup ml-server --workdir $WORKDIR --model_vac model_vac_gs_lut_ani_al --filebased &

# ============================================================================
# HELPERS
# ============================================================================
init_logbook() {
    local logname=$1
    # ovverride if present
    echo "" > $logname
    # write preamble
    printf "\n MD Simulation running on GPU: %s\n" $HOSTNAME       >> $logname
    printf " > .prmtop file  = %s\n" $PRMTOP                       >> $logname
    printf " > input scripts = %s\n" $INPDIR                       >> $logname
    printf " > output dir    = %s\n\n" $PBS_O_WORKDIR              >> $logname
}


mdrun() {
    local last=$INPCRD

    for ((step=$START;step<=$STOP;++step)); do
        # info to log
        jobi=`printf "md_%04d" $step`
        date=`date +%d"-"%b"-"%Y"-"%H:%M:%S`
        sdate=`date +%s`
        printf " %-10s job started at %s\n" $jobi $date  >> $LOG

	if [ $USE_GPU == true ]; then
        	pmemd.cuda -O -i $INPDIR/$JOBNAME.in -o $jobi.out -p $PRMTOP -c $last.rst -r $jobi.rst -x $jobi.nc -ref $last.rst
	else
		sander -O -i $INPDIR/$JOBNAME.in -o $jobi.out -p $PRMTOP -c $last.rst -r $jobi.rst -x $jobi.nc -ref $last.rst
	fi

        # info to log
        date=`date +%d"-"%b"-"%Y"-"%H:%M:%S`
        edate=`date +%s`
        etime=`date -u -d "0 $edate seconds - $sdate seconds" +"%H:%M:%S"`
        printf " %-10s job ended   at %s\n"  $jobi $date  >> $LOG
        printf " %-10s job elapsed : %s\n\n" $jobi $etime >> $LOG
        last=$jobi
    done
    
    printf "\n MD simulation terminated!\n" >> $LOG
}

single_run() {

    # info to log
    jobi=`printf "md_%04d" $step`
    date=`date +%d"-"%b"-"%Y"-"%H:%M:%S`
    sdate=`date +%s`
    printf " %-10s job started at %s\n" $jobi $date  >> $LOG

    if [ $USE_GPU == true ]; then
    	pmemd.cuda -O  -i $INPDIR/$JOBNAME.in -o $JOBNAME.out -p $PRMTOP -c $INPCRD.rst -x $JOBNAME.nc -r $JOBNAME.rst -ref $INPCRD.rst
    else
#	sander -O  -i $INPDIR/$JOBNAME.in -o $JOBNAME.out -p $PRMTOP -c $INPCRD.inpcrd -x $JOBNAME.nc -r $JOBNAME.rst -ref $INPCRD.inpcrd
#	sander -O  -i $INPDIR/$JOBNAME.in -o $JOBNAME.out -p $PRMTOP -c $INPCRD -x $JOBNAME.nc -r $JOBNAME.rst -ref $INPCRD
	#mpirun -np 32 sander.MPI -O  -i $INPDIR/$JOBNAME.in -o $JOBNAME.out -p $PRMTOP -c $INPCRD.rst -x $JOBNAME.nc -r $JOBNAME.rst -ref $INPCRD.rst
	sander -O  -i $INPDIR/$JOBNAME.in -o $JOBNAME.out -p $PRMTOP -c $INPCRD.rst -x $JOBNAME.nc -r $JOBNAME.rst -ref $INPCRD.rst
    fi

    date=`date +%d"-"%b"-"%Y"-"%H:%M:%S`
    edate=`date +%s`
    etime=`date -u -d "0 $edate seconds - $sdate seconds" +"%H:%M:%S"`
    printf " %-10s job ended   at %s\n"  $jobi $date  >> $LOG
    printf " %-10s job elapsed : %s\n\n" $jobi $etime >> $LOG

}

# ============================================================================
# MAIN
# ============================================================================

# Change to local directory. If it does not exist, create it
if [ ! -d $WORKDIR ] ; then mkdir -p $WORKDIR ; fi

cd $WORKDIR
    
    init_logbook $LOG
    sleep 20

#    cp $PBS_O_WORKDIR/01.plumed $WORKDIR/
    single_run
#    mdrun

cd -

# Copy everything back
rsync -a --progress $WORKDIR/ $PBS_O_WORKDIR/

# Remove local folder
if [ $? -eq 0 ] ; then rm -rf $WORKDIR ; fi

exit 0

