# One worker so each model is loaded into RAM only once.
# Several threads so the UI stays responsive while indexing runs in the background.
bind = "0.0.0.0:8000"
workers = 1
threads = 4
timeout = 300
accesslog = "-"


def post_worker_init(worker):
    from search import indexer

    indexer.start()
