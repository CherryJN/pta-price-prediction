## Paper Editing Convention

When editing `outputs/papers/PTA期货价格预测论文初稿.md`, also sync the Word document on the desktop.

Word formulas must be inserted as real Word equation objects with formatted math layout. Do not leave formulas as code-style LaTeX/plain text in the Word document.

Use:

```powershell
python scripts\sync_paper_word.py
```

The script updates both:

- `outputs/papers/PTA期货价格预测论文初稿.docx`
- `C:\Users\22072\OneDrive\Desktop\PTA期货价格预测论文初稿.docx`
