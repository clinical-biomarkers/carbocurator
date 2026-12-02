
# Set environmental variables
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_MAX_LOADED_MODELS=2
export OLLAMA_KEEP_ALIVE=30m
export OLLAMA_CONTEXT_LENGTH=20000
#export OLLAMA_KV_CACHE_TYPE=q8_0

# Python environment: the repo's .venv (see README, Setup)
source .venv/bin/activate


###################################################
start_time=$SECONDS
echo " Start Time:     $(date +%T)"



###################################################
ollama serve > ollama.log 2>&1 & disown

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"   # or: pip install -e .
python -u -m carbocurator run

#pkill ollama
###################################################
end_time=$SECONDS
echo " Finish Time:      $(date +%T)"
echo " Time Taken:       $((end_time - start_time)) seconds"