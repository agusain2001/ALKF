# Building Layout Generator

An automatic building layout generator that uses an evolutionary search algorithm to explore many possible building configurations on a 200m × 140m site, respecting geometric placement rules.
<img width="1919" height="926" alt="image" src="https://github.com/user-attachments/assets/e295da0c-e3c6-42d9-8939-f3669b0c8b34" />


## Quick Start

### Web Version (JavaScript)
1. Open `index.html` in a web browser
2. Adjust generation parameters (optional)
3. Click "Generate Layouts"
4. View multiple diverse layouts with statistics

### Python Version
```bash
# Install matplotlib if needed
pip install matplotlib numpy

# Run the generator
python layout_generator.py
```

Output:
- Displays matplotlib figure with 4 layouts
- Saves to `layouts_output.png`

### Streamlit App (Interactive Web UI)
```bash
# Install streamlit if needed
pip install streamlit matplotlib numpy

# Run the app
python -m streamlit run streamlit_app.py
```

Then open http://localhost:8501 in your browser.

## Features

- **Evolutionary Search Algorithm**: Generates diverse, optimized building layouts
- **Rule-Dominant Fitness Scoring**: Invalid layouts are heavily penalized (-1000 per violation)
- **Visual Output**: Canvas-based rendering with color-coded buildings and violation indicators
- **Configurable Parameters**: Population size, generations, mutation rate via UI sliders
- **Rule Status Badges**: Each layout shows "✅ All Rules Satisfied" or "❌ Violations: Rule X"
<img width="1480" height="758" alt="image" src="https://github.com/user-attachments/assets/02430fc6-9216-4abb-9eab-91ca530ddc89" />

## Rule Implementation Mapping

| Assignment Rule | Description | Implementation Function |
|-----------------|-------------|------------------------|
| **Rule 1** | Buildings fully inside site | `checkFullyInside()` |
| **Rule 2** | Building distance ≥ 15m (edge-to-edge) | `checkBuildingDistance()` |
| **Rule 3** | Boundary distance ≥ 10m (edge-to-edge) | `checkBoundaryDistance()` |
| **Rule 4** | Each Tower A needs Tower B within 60m | `checkNeighborMix()` |
| **Rule 5** | No overlap with central plaza | `checkNoPlazaOverlap()` |

## Technical Details

### Site Configuration
- **Site Size**: 200m × 140m rectangle
- **Coordinate System**: (0,0) to (200,140)

### Building Types
| Type | Dimensions | Color |
|------|------------|-------|
| Tower A | 30m × 20m | Blue (#4a90d9) |
| Tower B | 20m × 20m | Green (#5cb85c) |

### Central Plaza
- **Size**: 40m × 40m
- **Position**: Fixed at center (80, 50) - deterministic placement
- **Calculation**: X = (200-40)/2 = 80, Y = (140-40)/2 = 50

### Distance Measurement
All distances are measured **edge-to-edge** consistently:
- Rule 2: Building-to-building ≥ 15m
- Rule 3: Building-to-boundary ≥ 10m
- Rule 4: Tower A to nearest Tower B ≤ 60m

## Algorithm

### Evolutionary Search
Multiple layouts generated via evolutionary search with:

1. **Initial Population**: Random placements that may be partially invalid but are scored with penalties
2. **Fitness Function**: Rule-dominant scoring
   - `-1000` per rule violation (ensures rules dominate)
   - `+10` per building placed
   - `+0.01 × total area (m²)`
3. **Selection**: Tournament selection (top performers)
4. **Crossover**: Combine buildings from two parent layouts
5. **Mutation**: Add (30%), Remove (20%), or Move (50%) buildings
   - Note: Probabilities are tunable via CONFIG constants
6. **Diversity Enforcement**: Centroid-based distance hashing (threshold: 20m)

### Edge Cases
- If neighbor-mix (Rule 4) cannot be satisfied (no Tower B exists for a Tower A), the layout receives a hard penalty
- Layouts with 0 buildings are avoided in initial population

## File Structure

```
├── index.html           # Web UI with controls panel
├── styles.css           # Modern dark-themed styling
├── app.js               # JavaScript core logic
├── layout_generator.py  # Python version (standalone)
├── streamlit_app.py     # Streamlit interactive app
├── layouts_output.png   # Python output image
└── README.md            # This file
```

## Statistics Displayed

For each generated layout:
- ✅ Tower A count
- ✅ Tower B count
- ✅ Total built area (m²)
- ✅ Rule status for each of the 5 rules
- ✅ Overall validity badge

## Browser Compatibility

Works in all modern browsers with ES6+ support:
- Chrome, Firefox, Safari, Edge

## License

MIT
