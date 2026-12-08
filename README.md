# VPP Lifetime Sizing Studio (v7)
pip install -r requirements.txt
streamlit run app_v7.py
Presets (sidebar): Kanyakumari 1x, Kanyakumari 20x load with MW-scale limits, Generic template.
Bundled data in data/ (solar, wind, load, load_x20). Choose "Upload my CSVs" to use your own.
Files: app_v7.py (interface), vpp_backend_v5.py (model + NSGA-II), vpp_export.py (figures, Excel).
