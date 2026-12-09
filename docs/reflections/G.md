# G batch scoring reflection

This job loads the frozen model and predicts for January without fitting. Training inside this job could accidentally use labels unavailable at scoring time, and rebuilding a model during inference could change rankings across retries. The model and source checksums let an operator confirm which inputs produced the published CSV.
