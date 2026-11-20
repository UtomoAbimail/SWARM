# Filter git "clean" untuk notebook: kosongkan output & nomor eksekusi SEBELUM masuk ke git.
# Kenapa: output notebook berisi gambar frame (wajah peserta) -> tidak boleh ikut ke repo (aturan lomba & privasi).
# File .ipynb di folder kerja TIDAK berubah; hanya versi yang disimpan git yang dibersihkan.
# Dipasang lewat .gitattributes (*.ipynb filter=nbbersih) + git config filter.nbbersih.clean.
import json
import sys

notebook = json.load(sys.stdin)
for cell in notebook.get("cells", []):
    if cell.get("cell_type") == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
json.dump(notebook, sys.stdout, ensure_ascii=False, indent=1)
sys.stdout.write("\n")
