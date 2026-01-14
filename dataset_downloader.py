from huggingface_hub import snapshot_download
snapshot_download(repo_id="LanguageBind/Video-LLaVA", allow_patterns="videochatgpt_tune*", repo_type="dataset", 
                  local_dir="/root/autodl-tmp/datasets/sga/pretrain/", local_dir_use_symlinks=False)