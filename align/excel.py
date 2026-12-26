"""Write aligned Excel data without interpreting corpus text as formulas."""

def write_sheet(writer, frame, name):
    """Preserve literal formulas and Excel error tokens as strings on export."""
    name = str(name)[:31]
    frame.to_excel(writer, sheet_name=name, index=False)
    sheet = writer.sheets[name]
    for row in sheet.iter_rows():
        for cell in row:
            if cell.data_type in ("f", "e"):
                cell.data_type = "s"
