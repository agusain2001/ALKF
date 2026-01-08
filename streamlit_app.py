"""
Building Layout Generator - Streamlit Application

Interactive web application for generating and visualizing building layouts
using evolutionary search algorithm.

Run with: streamlit run streamlit_app.py
"""

import streamlit as st
import random
import math
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# ===== PAGE CONFIG =====
st.set_page_config(
    page_title="Building Layout Generator",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===== CUSTOM CSS =====
st.markdown("""
<style>

    .main-header {
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #6366f1, #8b5cf6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 700;
    }
    .subtitle {
        text-align: center;
        color: #a0a0b0;
        margin-bottom: 2rem;
    }
    .stat-card {
        background: rgba(30, 30, 50, 0.8);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    .stat-value {
        font-size: 2rem;
        font-weight: 700;
        color: #6366f1;
    }
    .stat-label {
        font-size: 0.8rem;
        color: #a0a0b0;
        text-transform: uppercase;
    }
    .valid-badge {
        background: rgba(34, 197, 94, 0.2);
        color: #22c55e;
        padding: 0.25rem 0.75rem;
        border-radius: 6px;
        font-weight: 600;
    }
    .invalid-badge {
        background: rgba(217, 83, 79, 0.2);
        color: #d9534f;
        padding: 0.25rem 0.75rem;
        border-radius: 6px;
        font-weight: 600;
    }
    .rule-pass {
        color: #22c55e;
    }
    .rule-fail {
        color: #d9534f;
    }
</style>
""", unsafe_allow_html=True)


# ===== CONFIGURATION =====

@dataclass
class Config:
    SITE_WIDTH: float = 200.0
    SITE_HEIGHT: float = 140.0
    TOWER_A_WIDTH: float = 30.0
    TOWER_A_HEIGHT: float = 20.0
    TOWER_B_WIDTH: float = 20.0
    TOWER_B_HEIGHT: float = 20.0
    PLAZA_WIDTH: float = 40.0
    PLAZA_HEIGHT: float = 40.0
    PLAZA_X: float = 80.0
    PLAZA_Y: float = 50.0
    MIN_BUILDING_DISTANCE: float = 15.0
    MIN_BOUNDARY_DISTANCE: float = 10.0
    NEIGHBOR_MIX_DISTANCE: float = 60.0
    VIOLATION_PENALTY: float = -1000.0
    BUILDING_BONUS: float = 10.0
    AREA_BONUS_MULTIPLIER: float = 0.01
    DIVERSITY_THRESHOLD: float = 20.0
    MUTATION_ADD: float = 0.30
    MUTATION_REMOVE: float = 0.20
    MUTATION_MOVE: float = 0.50


CONFIG = Config()


# ===== BUILDING CLASS =====

@dataclass
class Building:
    x: float
    y: float
    building_type: str
    
    @property
    def width(self) -> float:
        return CONFIG.TOWER_A_WIDTH if self.building_type == 'A' else CONFIG.TOWER_B_WIDTH
    
    @property
    def height(self) -> float:
        return CONFIG.TOWER_A_HEIGHT if self.building_type == 'A' else CONFIG.TOWER_B_HEIGHT
    
    @property
    def bounds(self) -> Dict[str, float]:
        return {
            'left': self.x,
            'right': self.x + self.width,
            'bottom': self.y,
            'top': self.y + self.height
        }
    
    @property
    def center(self) -> Tuple[float, float]:
        return (self.x + self.width / 2, self.y + self.height / 2)
    
    @property
    def area(self) -> float:
        return self.width * self.height
    
    def clone(self) -> 'Building':
        return Building(self.x, self.y, self.building_type)


# ===== GEOMETRY UTILITIES =====

class Geometry:
    @staticmethod
    def rectangles_overlap(rect1: Dict, rect2: Dict) -> bool:
        return not (
            rect1['right'] <= rect2['left'] or
            rect1['left'] >= rect2['right'] or
            rect1['top'] <= rect2['bottom'] or
            rect1['bottom'] >= rect2['top']
        )
    
    @staticmethod
    def edge_to_edge_distance(rect1: Dict, rect2: Dict) -> float:
        if Geometry.rectangles_overlap(rect1, rect2):
            return 0.0
        
        dx = 0.0
        dy = 0.0
        
        if rect1['right'] < rect2['left']:
            dx = rect2['left'] - rect1['right']
        elif rect2['right'] < rect1['left']:
            dx = rect1['left'] - rect2['right']
        
        if rect1['top'] < rect2['bottom']:
            dy = rect2['bottom'] - rect1['top']
        elif rect2['top'] < rect1['bottom']:
            dy = rect1['bottom'] - rect2['top']
        
        if dx == 0:
            return dy
        if dy == 0:
            return dx
        
        return math.sqrt(dx * dx + dy * dy)
    
    @staticmethod
    def is_inside_site(building: Building) -> bool:
        bounds = building.bounds
        return (bounds['left'] >= 0 and
                bounds['right'] <= CONFIG.SITE_WIDTH and
                bounds['bottom'] >= 0 and
                bounds['top'] <= CONFIG.SITE_HEIGHT)
    
    @staticmethod
    def overlaps_plaza(building: Building) -> bool:
        building_bounds = building.bounds
        plaza_bounds = {
            'left': CONFIG.PLAZA_X,
            'right': CONFIG.PLAZA_X + CONFIG.PLAZA_WIDTH,
            'bottom': CONFIG.PLAZA_Y,
            'top': CONFIG.PLAZA_Y + CONFIG.PLAZA_HEIGHT
        }
        return Geometry.rectangles_overlap(building_bounds, plaza_bounds)
    
    @staticmethod
    def distance_to_boundary(building: Building) -> float:
        bounds = building.bounds
        return min(
            bounds['left'],
            CONFIG.SITE_WIDTH - bounds['right'],
            bounds['bottom'],
            CONFIG.SITE_HEIGHT - bounds['top']
        )


# ===== VIOLATION CLASS =====

@dataclass
class Violation:
    rule: int
    message: str
    details: Dict = field(default_factory=dict)


# ===== LAYOUT CLASS =====

class Layout:
    def __init__(self, buildings: List[Building] = None):
        self.buildings: List[Building] = buildings if buildings else []
        self._violations: Optional[Dict] = None
        self._fitness: Optional[float] = None
    
    def add_building(self, building: Building):
        self.buildings.append(building)
        self._invalidate_cache()
    
    def remove_building(self, index: int):
        self.buildings.pop(index)
        self._invalidate_cache()
    
    def _invalidate_cache(self):
        self._violations = None
        self._fitness = None
    
    def get_buildings_by_type(self, building_type: str) -> List[Building]:
        return [b for b in self.buildings if b.building_type == building_type]
    
    @property
    def tower_a_count(self) -> int:
        return len(self.get_buildings_by_type('A'))
    
    @property
    def tower_b_count(self) -> int:
        return len(self.get_buildings_by_type('B'))
    
    @property
    def total_area(self) -> float:
        return sum(b.area for b in self.buildings)
    
    @property
    def average_centroid(self) -> Tuple[float, float]:
        if not self.buildings:
            return (CONFIG.SITE_WIDTH / 2, CONFIG.SITE_HEIGHT / 2)
        centers = [b.center for b in self.buildings]
        avg_x = sum(c[0] for c in centers) / len(centers)
        avg_y = sum(c[1] for c in centers) / len(centers)
        return (avg_x, avg_y)
    
    def check_fully_inside(self) -> List[Violation]:
        violations = []
        for i, building in enumerate(self.buildings):
            if not Geometry.is_inside_site(building):
                violations.append(Violation(rule=1, message=f"Building {i} outside site", details={'building_index': i}))
        return violations
    
    def check_building_distance(self) -> List[Violation]:
        violations = []
        for i in range(len(self.buildings)):
            for j in range(i + 1, len(self.buildings)):
                dist = Geometry.edge_to_edge_distance(self.buildings[i].bounds, self.buildings[j].bounds)
                if dist < CONFIG.MIN_BUILDING_DISTANCE:
                    violations.append(Violation(rule=2, message=f"Buildings {i} and {j} too close: {dist:.1f}m", details={'buildings': (i, j), 'distance': dist}))
        return violations
    
    def check_boundary_distance(self) -> List[Violation]:
        violations = []
        for i, building in enumerate(self.buildings):
            dist = Geometry.distance_to_boundary(building)
            if dist < CONFIG.MIN_BOUNDARY_DISTANCE:
                violations.append(Violation(rule=3, message=f"Building {i} too close to boundary: {dist:.1f}m", details={'building_index': i, 'distance': dist}))
        return violations
    
    def check_neighbor_mix(self) -> List[Violation]:
        violations = []
        tower_as = self.get_buildings_by_type('A')
        tower_bs = self.get_buildings_by_type('B')
        
        for tower_a in tower_as:
            has_neighbor_b = False
            for tower_b in tower_bs:
                dist = Geometry.edge_to_edge_distance(tower_a.bounds, tower_b.bounds)
                if dist <= CONFIG.NEIGHBOR_MIX_DISTANCE:
                    has_neighbor_b = True
                    break
            if not has_neighbor_b:
                idx = self.buildings.index(tower_a)
                violations.append(Violation(rule=4, message=f"Tower A at index {idx} has no Tower B within {CONFIG.NEIGHBOR_MIX_DISTANCE}m", details={'building_index': idx}))
        return violations
    
    def check_no_plaza_overlap(self) -> List[Violation]:
        violations = []
        for i, building in enumerate(self.buildings):
            if Geometry.overlaps_plaza(building):
                violations.append(Violation(rule=5, message=f"Building {i} overlaps central plaza", details={'building_index': i}))
        return violations
    
    def get_all_violations(self) -> Dict[str, List[Violation]]:
        if self._violations is not None:
            return self._violations
        self._violations = {
            'rule1': self.check_fully_inside(),
            'rule2': self.check_building_distance(),
            'rule3': self.check_boundary_distance(),
            'rule4': self.check_neighbor_mix(),
            'rule5': self.check_no_plaza_overlap()
        }
        return self._violations
    
    def get_violation_counts(self) -> Dict[str, int]:
        v = self.get_all_violations()
        counts = {f'rule{i}': len(v[f'rule{i}']) for i in range(1, 6)}
        counts['total'] = sum(counts.values())
        return counts
    
    def is_valid(self) -> bool:
        return self.get_violation_counts()['total'] == 0
    
    def calculate_fitness(self) -> float:
        if self._fitness is not None:
            return self._fitness
        violations = self.get_violation_counts()
        fitness = violations['total'] * CONFIG.VIOLATION_PENALTY
        fitness += len(self.buildings) * CONFIG.BUILDING_BONUS
        fitness += self.total_area * CONFIG.AREA_BONUS_MULTIPLIER
        self._fitness = fitness
        return fitness
    
    def clone(self) -> 'Layout':
        return Layout([b.clone() for b in self.buildings])


# ===== LAYOUT GENERATOR =====

class LayoutGenerator:
    def __init__(self, population_size: int = 50, generations: int = 100, 
                 mutation_rate: float = 0.3, layouts_to_return: int = 4):
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.layouts_to_return = layouts_to_return
    
    def random_position(self, building_type: str) -> Tuple[float, float]:
        width = CONFIG.TOWER_A_WIDTH if building_type == 'A' else CONFIG.TOWER_B_WIDTH
        height = CONFIG.TOWER_A_HEIGHT if building_type == 'A' else CONFIG.TOWER_B_HEIGHT
        max_x = CONFIG.SITE_WIDTH - width
        max_y = CONFIG.SITE_HEIGHT - height
        return (random.random() * max_x, random.random() * max_y)
    
    def generate_random_layout(self) -> Layout:
        layout = Layout()
        num_buildings = random.randint(3, 10)
        for _ in range(num_buildings):
            building_type = 'A' if random.random() < 0.45 else 'B'
            x, y = self.random_position(building_type)
            layout.add_building(Building(x, y, building_type))
        return layout
    
    def initialize_population(self) -> List[Layout]:
        return [self.generate_random_layout() for _ in range(self.population_size)]
    
    def tournament_select(self, population: List[Layout], tournament_size: int = 3) -> Layout:
        tournament = random.sample(population, min(tournament_size, len(population)))
        tournament.sort(key=lambda l: l.calculate_fitness(), reverse=True)
        return tournament[0]
    
    def crossover(self, parent1: Layout, parent2: Layout) -> Layout:
        child = Layout()
        all_buildings = parent1.buildings + parent2.buildings
        num_to_take = random.randint(1, max(1, len(all_buildings) // 2))
        random.shuffle(all_buildings)
        for i in range(min(num_to_take, len(all_buildings))):
            child.add_building(all_buildings[i].clone())
        return child
    
    def mutate(self, layout: Layout) -> Layout:
        if random.random() > self.mutation_rate:
            return layout
        mutated = layout.clone()
        rand = random.random()
        
        if rand < CONFIG.MUTATION_ADD:
            building_type = 'A' if random.random() < 0.5 else 'B'
            x, y = self.random_position(building_type)
            mutated.add_building(Building(x, y, building_type))
        elif rand < CONFIG.MUTATION_ADD + CONFIG.MUTATION_REMOVE:
            if len(mutated.buildings) > 1:
                idx = random.randint(0, len(mutated.buildings) - 1)
                mutated.remove_building(idx)
        else:
            if mutated.buildings:
                idx = random.randint(0, len(mutated.buildings) - 1)
                building = mutated.buildings[idx]
                x, y = self.random_position(building.building_type)
                building.x = x
                building.y = y
                mutated._invalidate_cache()
        return mutated
    
    def centroid_distance(self, layout1: Layout, layout2: Layout) -> float:
        c1 = layout1.average_centroid
        c2 = layout2.average_centroid
        return math.sqrt((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2)
    
    def is_diverse(self, layout: Layout, existing_layouts: List[Layout]) -> bool:
        for existing in existing_layouts:
            if self.centroid_distance(layout, existing) < CONFIG.DIVERSITY_THRESHOLD:
                return False
        return True
    
    def enforce_diversity(self, population: List[Layout]) -> List[Layout]:
        diverse = []
        sorted_pop = sorted(population, key=lambda l: l.calculate_fitness(), reverse=True)
        for layout in sorted_pop:
            if self.is_diverse(layout, diverse):
                diverse.append(layout)
        return diverse
    
    def generate(self, progress_callback=None) -> List[Layout]:
        population = self.initialize_population()
        
        for gen in range(self.generations):
            if progress_callback:
                progress_callback(gen / self.generations)
            
            population.sort(key=lambda l: l.calculate_fitness(), reverse=True)
            
            if gen % 10 == 0:
                population = self.enforce_diversity(population)
            
            while len(population) < self.population_size:
                population.append(self.generate_random_layout())
            
            survivors = population[:self.population_size // 2]
            offspring = []
            
            while len(survivors) + len(offspring) < self.population_size:
                parent1 = self.tournament_select(survivors)
                parent2 = self.tournament_select(survivors)
                child = self.crossover(parent1, parent2)
                child = self.mutate(child)
                offspring.append(child)
            
            population = survivors + offspring
        
        if progress_callback:
            progress_callback(1.0)
        
        population.sort(key=lambda l: l.calculate_fitness(), reverse=True)
        diverse_results = self.enforce_diversity(population)
        return diverse_results[:self.layouts_to_return]


# ===== VISUALIZATION =====

def plot_layout(layout: Layout, title: str = "Layout") -> plt.Figure:
    """Create a matplotlib figure for a single layout."""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Colors
    TOWER_A_COLOR = '#4a90d9'
    TOWER_B_COLOR = '#5cb85c'
    PLAZA_COLOR = '#f0ad4e'
    VIOLATION_COLOR = '#d9534f'
    SITE_COLOR = '#2a2a4a'
    
    ax.set_facecolor(SITE_COLOR)
    fig.patch.set_facecolor('none')
    
    padding = 5
    ax.set_xlim(-padding, CONFIG.SITE_WIDTH + padding)
    ax.set_ylim(-padding, CONFIG.SITE_HEIGHT + padding)
    ax.set_aspect('equal')
    
    # Site boundary
    site_rect = patches.Rectangle(
        (0, 0), CONFIG.SITE_WIDTH, CONFIG.SITE_HEIGHT,
        linewidth=2, edgecolor='black', facecolor='none',
        linestyle='--', alpha=0.6
    )
    ax.add_patch(site_rect)
    
    # Plaza
    plaza_rect = patches.Rectangle(
        (CONFIG.PLAZA_X, CONFIG.PLAZA_Y), CONFIG.PLAZA_WIDTH, CONFIG.PLAZA_HEIGHT,
        linewidth=2, edgecolor=PLAZA_COLOR, facecolor=PLAZA_COLOR, alpha=0.3
    )
    ax.add_patch(plaza_rect)
    ax.text(CONFIG.PLAZA_X + CONFIG.PLAZA_WIDTH / 2, CONFIG.PLAZA_Y + CONFIG.PLAZA_HEIGHT / 2,
            'PLAZA', ha='center', va='center', fontsize=10, color=PLAZA_COLOR, fontweight='bold')
    
    # Get violations
    violations = layout.get_all_violations()
    violating_buildings = set()
    
    for v in violations['rule1']:
        violating_buildings.add(v.details['building_index'])
    for v in violations['rule3']:
        violating_buildings.add(v.details['building_index'])
    for v in violations['rule4']:
        violating_buildings.add(v.details['building_index'])
    for v in violations['rule5']:
        violating_buildings.add(v.details['building_index'])
    
    # Rule 2 violation lines
    for v in violations['rule2']:
        i, j = v.details['buildings']
        violating_buildings.add(i)
        violating_buildings.add(j)
        b1, b2 = layout.buildings[i], layout.buildings[j]
        c1, c2 = b1.center, b2.center
        ax.plot([c1[0], c2[0]], [c1[1], c2[1]], 
               color=VIOLATION_COLOR, linestyle='--', linewidth=1.5, alpha=0.8)
        mid_x, mid_y = (c1[0] + c2[0]) / 2, (c1[1] + c2[1]) / 2
        ax.text(mid_x, mid_y + 3, f"{v.details['distance']:.1f}m", 
               ha='center', fontsize=8, color=VIOLATION_COLOR)
    
    # Buildings
    for i, building in enumerate(layout.buildings):
        has_violation = i in violating_buildings
        color = VIOLATION_COLOR if has_violation else (
            TOWER_A_COLOR if building.building_type == 'A' else TOWER_B_COLOR
        )
        rect = patches.Rectangle(
            (building.x, building.y), building.width, building.height,
            linewidth=2, edgecolor=color, facecolor=color, alpha=0.7
        )
        ax.add_patch(rect)
        cx, cy = building.center
        ax.text(cx, cy, building.building_type, ha='center', va='center',
               fontsize=12, color='white', fontweight='bold')
    
    # Scale
    ax.plot([5, 25], [-3, -3], color='black', linewidth=2, alpha=0.8)
    ax.text(15, -6, '20m', ha='center', fontsize=8, color='black', alpha=0.8)
    
    # Title
    ax.set_title(title, fontsize=12, color='white', pad=10)
    ax.axis('off')
    
    plt.tight_layout()
    return fig


# ===== STREAMLIT APP =====

def main():
    # Header
    st.markdown('<h1 class="main-header">🏗️ Building Layout Generator</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Evolutionary search for optimal building placement on a 200m × 140m site</p>', unsafe_allow_html=True)
    
    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Generation Controls")
        
        population_size = st.slider("Population Size", 20, 200, 50, step=10)
        generations = st.slider("Generations", 50, 500, 100, step=25)
        mutation_rate = st.slider("Mutation Rate", 0.1, 0.8, 0.3, step=0.05)
        num_layouts = st.slider("Layouts to Generate", 2, 8, 4)
        
        st.divider()
        
        # Legend
        st.subheader("📋 Legend")
        st.markdown("""
        - 🟦 **Tower A** (30m × 20m)
        - 🟩 **Tower B** (20m × 20m)
        - 🟨 **Central Plaza** (40m × 40m)
        - ⬜ **Site Boundary** (200m × 140m)
        """)
        
        st.divider()
        
        # Rules
        st.subheader("📐 Placement Rules")
        st.markdown("""
        1. Buildings fully inside site
        2. Building distance ≥ 15m
        3. Boundary distance ≥ 10m
        4. Each Tower A needs Tower B within 60m
        5. No overlap with central plaza
        """)
    
    # Main content
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        generate_button = st.button("🚀 Generate Layouts", type="primary", use_container_width=True)
    
    if generate_button:
        # Progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        def update_progress(progress):
            progress_bar.progress(progress)
            status_text.text(f"Generation {int(progress * generations)}/{generations}")
        
        # Generate layouts
        generator = LayoutGenerator(
            population_size=population_size,
            generations=generations,
            mutation_rate=mutation_rate,
            layouts_to_return=num_layouts
        )
        
        with st.spinner("Evolving building layouts..."):
            layouts = generator.generate(progress_callback=update_progress)
        
        progress_bar.progress(1.0)
        status_text.text("✅ Complete!")
        
        # Store layouts in session state
        st.session_state['layouts'] = layouts
    
    # Display layouts
    if 'layouts' in st.session_state:
        layouts = st.session_state['layouts']
        
        st.divider()
        st.header("📊 Generated Layouts")
        
        # Create columns for layouts
        cols = st.columns(2)
        
        for idx, layout in enumerate(layouts):
            with cols[idx % 2]:
                violations = layout.get_violation_counts()
                is_valid = violations['total'] == 0
                
                # Card header
                if is_valid:
                    st.markdown(f"### Layout #{idx + 1} <span class='valid-badge'>✅ All Rules Satisfied</span>", unsafe_allow_html=True)
                else:
                    st.markdown(f"### Layout #{idx + 1} <span class='invalid-badge'>❌ {violations['total']} Violation(s)</span>", unsafe_allow_html=True)
                
                # Plot
                fig = plot_layout(layout, f"")
                st.pyplot(fig)
                plt.close(fig)
                
                # Stats
                stat_cols = st.columns(3)
                with stat_cols[0]:
                    st.metric("Tower A", layout.tower_a_count)
                with stat_cols[1]:
                    st.metric("Tower B", layout.tower_b_count)
                with stat_cols[2]:
                    st.metric("Total Area", f"{layout.total_area:,.0f} m²")
                
                # Rule status
                rule_names = ["Inside Site", "Building Dist", "Boundary Dist", "Neighbor Mix", "No Plaza Overlap"]
                rule_status = []
                for r in range(1, 6):
                    count = violations[f'rule{r}']
                    if count == 0:
                        rule_status.append(f"✅ R{r}")
                    else:
                        rule_status.append(f"❌ R{r}({count})")
                
                st.caption(" | ".join(rule_status))
                st.divider()
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; color: #666;'>"
        "Built with evolutionary search algorithm • Edge-to-edge distance measurement • Rule-dominant fitness scoring"
        "</p>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
