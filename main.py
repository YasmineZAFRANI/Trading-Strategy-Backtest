from scripts.get_jobs_from_rss import fetch_rss_jobs

# Lien vers un flux RSS d'emplois (exemple ici avec Remotive.io pour remote jobs tech)
rss_url = "https://remotive.io/remote-jobs/rss"

# Dossier où stocker les données
output_folder = "data"

# Lancer la récupération
fetch_rss_jobs(rss_url, output_folder)
