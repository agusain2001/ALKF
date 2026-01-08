/**
 * Building Layout Generator
 * 
 * Uses evolutionary search algorithm to generate optimal building layouts
 * on a 200m × 140m site with rule-dominant fitness scoring.
 * 
 * Rule Implementation Mapping:
 * - Rule 1: checkFullyInside()     - Buildings fully inside site
 * - Rule 2: checkBuildingDistance() - Building distance ≥ 15m (edge-to-edge)
 * - Rule 3: checkBoundaryDistance() - Boundary distance ≥ 10m (edge-to-edge)
 * - Rule 4: checkNeighborMix()      - Each Tower A needs Tower B within 60m (edge-to-edge)
 * - Rule 5: checkNoPlazaOverlap()   - No overlap with central plaza
 */

// ===== CONSTANTS & CONFIGURATION =====

const CONFIG = {
    // Site dimensions
    SITE: { width: 200, height: 140 },
    
    // Building types
    TOWER_A: { width: 30, height: 20, type: 'A', color: '#4a90d9' },
    TOWER_B: { width: 20, height: 20, type: 'B', color: '#5cb85c' },
    
    // Central plaza - Fixed at center: (200-40)/2 = 80, (140-40)/2 = 50
    PLAZA: { 
        width: 40, 
        height: 40, 
        x: 80,  // Deterministic center position
        y: 50   // Deterministic center position
    },
    
    // Rule thresholds (all distances are edge-to-edge)
    MIN_BUILDING_DISTANCE: 15,  // Rule 2
    MIN_BOUNDARY_DISTANCE: 10,  // Rule 3
    NEIGHBOR_MIX_DISTANCE: 60,  // Rule 4
    
    // Fitness scoring (rule-dominant)
    VIOLATION_PENALTY: -1000,   // Heavy penalty per rule violation
    BUILDING_BONUS: 10,         // Bonus per building placed
    AREA_BONUS_MULTIPLIER: 0.01, // Bonus multiplier for total area
    
    // Diversity enforcement
    DIVERSITY_THRESHOLD: 20,    // Minimum centroid distance for diversity
    
    // Mutation probabilities (tunable)
    MUTATION_ADD: 0.30,         // Probability to add a building
    MUTATION_REMOVE: 0.20,      // Probability to remove a building
    MUTATION_MOVE: 0.50,        // Probability to move a building
    
    // Canvas rendering
    CANVAS_SCALE: 2,            // Pixels per meter
    CANVAS_PADDING: 20          // Padding around site
};

// ===== BUILDING CLASS =====

class Building {
    constructor(x, y, type) {
        this.x = x;  // Bottom-left corner X
        this.y = y;  // Bottom-left corner Y
        this.type = type;
        
        const template = type === 'A' ? CONFIG.TOWER_A : CONFIG.TOWER_B;
        this.width = template.width;
        this.height = template.height;
        this.color = template.color;
    }
    
    // Get building bounds
    get bounds() {
        return {
            left: this.x,
            right: this.x + this.width,
            top: this.y + this.height,
            bottom: this.y
        };
    }
    
    // Get center point
    get center() {
        return {
            x: this.x + this.width / 2,
            y: this.y + this.height / 2
        };
    }
    
    // Get area
    get area() {
        return this.width * this.height;
    }
    
    // Clone building
    clone() {
        return new Building(this.x, this.y, this.type);
    }
}

// ===== GEOMETRY UTILITIES =====

const Geometry = {
    /**
     * Check if two rectangles overlap
     */
    rectanglesOverlap(rect1, rect2) {
        return !(
            rect1.right <= rect2.left ||
            rect1.left >= rect2.right ||
            rect1.top <= rect2.bottom ||
            rect1.bottom >= rect2.top
        );
    },
    
    /**
     * Calculate minimum edge-to-edge distance between two rectangles
     * Returns 0 if rectangles overlap
     */
    edgeToEdgeDistance(rect1, rect2) {
        // Check for overlap first
        if (this.rectanglesOverlap(rect1, rect2)) {
            return 0;
        }
        
        // Calculate horizontal and vertical gaps
        let dx = 0;
        let dy = 0;
        
        // Horizontal distance
        if (rect1.right < rect2.left) {
            dx = rect2.left - rect1.right;
        } else if (rect2.right < rect1.left) {
            dx = rect1.left - rect2.right;
        }
        
        // Vertical distance
        if (rect1.top < rect2.bottom) {
            dy = rect2.bottom - rect1.top;
        } else if (rect2.top < rect1.bottom) {
            dy = rect1.bottom - rect2.top;
        }
        
        // If aligned on one axis, return the gap on the other
        if (dx === 0) return dy;
        if (dy === 0) return dx;
        
        // Corner-to-corner distance
        return Math.sqrt(dx * dx + dy * dy);
    },
    
    /**
     * Check if a building is fully inside the site (Rule 1)
     */
    isInsideSite(building) {
        const bounds = building.bounds;
        return bounds.left >= 0 &&
               bounds.right <= CONFIG.SITE.width &&
               bounds.bottom >= 0 &&
               bounds.top <= CONFIG.SITE.height;
    },
    
    /**
     * Check if a building overlaps with the plaza (Rule 5)
     */
    overlapsPlaza(building) {
        const buildingBounds = building.bounds;
        const plazaBounds = {
            left: CONFIG.PLAZA.x,
            right: CONFIG.PLAZA.x + CONFIG.PLAZA.width,
            bottom: CONFIG.PLAZA.y,
            top: CONFIG.PLAZA.y + CONFIG.PLAZA.height
        };
        return this.rectanglesOverlap(buildingBounds, plazaBounds);
    },
    
    /**
     * Calculate distance from building to nearest site boundary (Rule 3)
     */
    distanceToBoundary(building) {
        const bounds = building.bounds;
        return Math.min(
            bounds.left,                           // Distance to left edge
            CONFIG.SITE.width - bounds.right,      // Distance to right edge
            bounds.bottom,                         // Distance to bottom edge
            CONFIG.SITE.height - bounds.top        // Distance to top edge
        );
    }
};

// ===== LAYOUT CLASS =====

class Layout {
    constructor(buildings = []) {
        this.buildings = buildings;
        this._violations = null;
        this._fitness = null;
    }
    
    // Add a building
    addBuilding(building) {
        this.buildings.push(building);
        this._invalidateCache();
    }
    
    // Remove a building by index
    removeBuilding(index) {
        this.buildings.splice(index, 1);
        this._invalidateCache();
    }
    
    // Invalidate cached calculations
    _invalidateCache() {
        this._violations = null;
        this._fitness = null;
    }
    
    // Get buildings by type
    getBuildingsByType(type) {
        return this.buildings.filter(b => b.type === type);
    }
    
    // Get tower counts
    get towerACounts() {
        return this.getBuildingsByType('A').length;
    }
    
    get towerBCounts() {
        return this.getBuildingsByType('B').length;
    }
    
    // Get total built area
    get totalArea() {
        return this.buildings.reduce((sum, b) => sum + b.area, 0);
    }
    
    // Calculate average centroid (for diversity)
    get averageCentroid() {
        if (this.buildings.length === 0) {
            return { x: CONFIG.SITE.width / 2, y: CONFIG.SITE.height / 2 };
        }
        const sum = this.buildings.reduce(
            (acc, b) => ({ x: acc.x + b.center.x, y: acc.y + b.center.y }),
            { x: 0, y: 0 }
        );
        return {
            x: sum.x / this.buildings.length,
            y: sum.y / this.buildings.length
        };
    }
    
    // ===== RULE VALIDATORS =====
    
    /**
     * Rule 1: All buildings must be fully inside the site
     */
    checkFullyInside() {
        const violations = [];
        for (let i = 0; i < this.buildings.length; i++) {
            if (!Geometry.isInsideSite(this.buildings[i])) {
                violations.push({ rule: 1, buildingIndex: i, message: `Building ${i} outside site` });
            }
        }
        return violations;
    }
    
    /**
     * Rule 2: Distance between any two buildings ≥ 15m (edge-to-edge)
     */
    checkBuildingDistance() {
        const violations = [];
        for (let i = 0; i < this.buildings.length; i++) {
            for (let j = i + 1; j < this.buildings.length; j++) {
                const dist = Geometry.edgeToEdgeDistance(
                    this.buildings[i].bounds,
                    this.buildings[j].bounds
                );
                if (dist < CONFIG.MIN_BUILDING_DISTANCE) {
                    violations.push({
                        rule: 2,
                        buildings: [i, j],
                        distance: dist,
                        message: `Buildings ${i} and ${j} too close: ${dist.toFixed(1)}m`
                    });
                }
            }
        }
        return violations;
    }
    
    /**
     * Rule 3: Distance from any building to site boundary ≥ 10m (edge-to-edge)
     */
    checkBoundaryDistance() {
        const violations = [];
        for (let i = 0; i < this.buildings.length; i++) {
            const dist = Geometry.distanceToBoundary(this.buildings[i]);
            if (dist < CONFIG.MIN_BOUNDARY_DISTANCE) {
                violations.push({
                    rule: 3,
                    buildingIndex: i,
                    distance: dist,
                    message: `Building ${i} too close to boundary: ${dist.toFixed(1)}m`
                });
            }
        }
        return violations;
    }
    
    /**
     * Rule 4: Every Tower A must have at least one Tower B within 60m (edge-to-edge)
     * Note: If neighbor-mix cannot be satisfied (no Tower B exists), layout receives hard penalty
     */
    checkNeighborMix() {
        const violations = [];
        const towerAs = this.buildings.filter(b => b.type === 'A');
        const towerBs = this.buildings.filter(b => b.type === 'B');
        
        for (const towerA of towerAs) {
            let hasNeighborB = false;
            
            for (const towerB of towerBs) {
                const dist = Geometry.edgeToEdgeDistance(towerA.bounds, towerB.bounds);
                if (dist <= CONFIG.NEIGHBOR_MIX_DISTANCE) {
                    hasNeighborB = true;
                    break;
                }
            }
            
            if (!hasNeighborB) {
                const idx = this.buildings.indexOf(towerA);
                violations.push({
                    rule: 4,
                    buildingIndex: idx,
                    message: `Tower A at index ${idx} has no Tower B within ${CONFIG.NEIGHBOR_MIX_DISTANCE}m`
                });
            }
        }
        return violations;
    }
    
    /**
     * Rule 5: No building footprints may overlap the central plaza
     */
    checkNoPlazaOverlap() {
        const violations = [];
        for (let i = 0; i < this.buildings.length; i++) {
            if (Geometry.overlapsPlaza(this.buildings[i])) {
                violations.push({
                    rule: 5,
                    buildingIndex: i,
                    message: `Building ${i} overlaps central plaza`
                });
            }
        }
        return violations;
    }
    
    /**
     * Run all rule checks and return violations
     */
    getAllViolations() {
        if (this._violations !== null) {
            return this._violations;
        }
        
        this._violations = {
            rule1: this.checkFullyInside(),
            rule2: this.checkBuildingDistance(),
            rule3: this.checkBoundaryDistance(),
            rule4: this.checkNeighborMix(),
            rule5: this.checkNoPlazaOverlap()
        };
        
        return this._violations;
    }
    
    /**
     * Get violation count per rule
     */
    getViolationCounts() {
        const v = this.getAllViolations();
        return {
            rule1: v.rule1.length,
            rule2: v.rule2.length,
            rule3: v.rule3.length,
            rule4: v.rule4.length,
            rule5: v.rule5.length,
            total: v.rule1.length + v.rule2.length + v.rule3.length + v.rule4.length + v.rule5.length
        };
    }
    
    /**
     * Check if all rules are satisfied
     */
    isValid() {
        return this.getViolationCounts().total === 0;
    }
    
    /**
     * Calculate fitness score (rule-dominant)
     * Rules dominate - invalid layouts are heavily penalized
     */
    calculateFitness() {
        if (this._fitness !== null) {
            return this._fitness;
        }
        
        const violations = this.getViolationCounts();
        
        // Start with penalties for violations (rule-dominant)
        let fitness = violations.total * CONFIG.VIOLATION_PENALTY;
        
        // Add bonuses only after considering violations
        fitness += this.buildings.length * CONFIG.BUILDING_BONUS;
        fitness += this.totalArea * CONFIG.AREA_BONUS_MULTIPLIER;
        
        this._fitness = fitness;
        return fitness;
    }
    
    /**
     * Clone the layout
     */
    clone() {
        return new Layout(this.buildings.map(b => b.clone()));
    }
}

// ===== LAYOUT GENERATOR (Evolutionary Algorithm) =====

class LayoutGenerator {
    constructor(options = {}) {
        this.populationSize = options.populationSize || 50;
        this.generations = options.generations || 100;
        this.mutationRate = options.mutationRate || 0.3;
        this.layoutsToReturn = options.layoutsToReturn || 4;
        this.onProgress = options.onProgress || (() => {});
    }
    
    /**
     * Generate a random building position within valid bounds
     */
    randomPosition(buildingType) {
        const template = buildingType === 'A' ? CONFIG.TOWER_A : CONFIG.TOWER_B;
        const maxX = CONFIG.SITE.width - template.width;
        const maxY = CONFIG.SITE.height - template.height;
        return {
            x: Math.random() * maxX,
            y: Math.random() * maxY
        };
    }
    
    /**
     * Generate a random layout
     * Note: Initial placements may be partially invalid but are scored with penalties
     */
    generateRandomLayout() {
        const layout = new Layout();
        
        // Random number of buildings (3-10)
        const numBuildings = Math.floor(Math.random() * 8) + 3;
        
        for (let i = 0; i < numBuildings; i++) {
            // Roughly equal distribution of types, with slight preference for B
            // to help satisfy neighbor-mix rule
            const type = Math.random() < 0.45 ? 'A' : 'B';
            const pos = this.randomPosition(type);
            layout.addBuilding(new Building(pos.x, pos.y, type));
        }
        
        return layout;
    }
    
    /**
     * Initialize population with random layouts
     */
    initializePopulation() {
        const population = [];
        for (let i = 0; i < this.populationSize; i++) {
            population.push(this.generateRandomLayout());
        }
        return population;
    }
    
    /**
     * Select parents using tournament selection
     */
    tournamentSelect(population, tournamentSize = 3) {
        const tournament = [];
        for (let i = 0; i < tournamentSize; i++) {
            const idx = Math.floor(Math.random() * population.length);
            tournament.push(population[idx]);
        }
        tournament.sort((a, b) => b.calculateFitness() - a.calculateFitness());
        return tournament[0];
    }
    
    /**
     * Crossover two layouts
     */
    crossover(parent1, parent2) {
        const child = new Layout();
        
        // Take buildings from both parents
        const allBuildings = [...parent1.buildings, ...parent2.buildings];
        
        // Randomly select subset
        const numToTake = Math.floor(Math.random() * allBuildings.length / 2) + 1;
        const shuffled = allBuildings.sort(() => Math.random() - 0.5);
        
        for (let i = 0; i < numToTake && i < shuffled.length; i++) {
            child.addBuilding(shuffled[i].clone());
        }
        
        return child;
    }
    
    /**
     * Mutate a layout
     * Probabilities are tunable via CONFIG
     */
    mutate(layout) {
        if (Math.random() > this.mutationRate) {
            return layout;
        }
        
        const mutated = layout.clone();
        const rand = Math.random();
        
        if (rand < CONFIG.MUTATION_ADD) {
            // Add a building
            const type = Math.random() < 0.5 ? 'A' : 'B';
            const pos = this.randomPosition(type);
            mutated.addBuilding(new Building(pos.x, pos.y, type));
        } else if (rand < CONFIG.MUTATION_ADD + CONFIG.MUTATION_REMOVE) {
            // Remove a building
            if (mutated.buildings.length > 1) {
                const idx = Math.floor(Math.random() * mutated.buildings.length);
                mutated.removeBuilding(idx);
            }
        } else {
            // Move a building
            if (mutated.buildings.length > 0) {
                const idx = Math.floor(Math.random() * mutated.buildings.length);
                const building = mutated.buildings[idx];
                const pos = this.randomPosition(building.type);
                building.x = pos.x;
                building.y = pos.y;
                mutated._invalidateCache();
            }
        }
        
        return mutated;
    }
    
    /**
     * Calculate centroid distance between two layouts (for diversity)
     */
    centroidDistance(layout1, layout2) {
        const c1 = layout1.averageCentroid;
        const c2 = layout2.averageCentroid;
        return Math.sqrt(Math.pow(c1.x - c2.x, 2) + Math.pow(c1.y - c2.y, 2));
    }
    
    /**
     * Check if layout is diverse enough from existing set
     */
    isDiverse(layout, existingLayouts) {
        for (const existing of existingLayouts) {
            if (this.centroidDistance(layout, existing) < CONFIG.DIVERSITY_THRESHOLD) {
                return false;
            }
        }
        return true;
    }
    
    /**
     * Remove near-duplicate layouts from population
     */
    enforceDiversity(population) {
        const diverse = [];
        const sorted = [...population].sort((a, b) => b.calculateFitness() - a.calculateFitness());
        
        for (const layout of sorted) {
            if (this.isDiverse(layout, diverse)) {
                diverse.push(layout);
            }
        }
        
        return diverse;
    }
    
    /**
     * Run the evolutionary algorithm
     */
    async generate() {
        let population = this.initializePopulation();
        
        for (let gen = 0; gen < this.generations; gen++) {
            // Report progress
            this.onProgress(gen / this.generations, `Generation ${gen + 1}/${this.generations}`);
            
            // Evaluate and sort
            population.sort((a, b) => b.calculateFitness() - a.calculateFitness());
            
            // Enforce diversity periodically
            if (gen % 10 === 0) {
                population = this.enforceDiversity(population);
            }
            
            // Ensure population size
            while (population.length < this.populationSize) {
                population.push(this.generateRandomLayout());
            }
            
            // Select top half
            const survivors = population.slice(0, Math.floor(this.populationSize / 2));
            
            // Create offspring
            const offspring = [];
            while (survivors.length + offspring.length < this.populationSize) {
                const parent1 = this.tournamentSelect(survivors);
                const parent2 = this.tournamentSelect(survivors);
                let child = this.crossover(parent1, parent2);
                child = this.mutate(child);
                offspring.push(child);
            }
            
            population = [...survivors, ...offspring];
            
            // Allow UI to update
            if (gen % 5 === 0) {
                await new Promise(resolve => setTimeout(resolve, 0));
            }
        }
        
        // Final sort and diversity enforcement
        population.sort((a, b) => b.calculateFitness() - a.calculateFitness());
        const diverseResults = this.enforceDiversity(population);
        
        this.onProgress(1, 'Complete!');
        
        // Return requested number of diverse layouts
        return diverseResults.slice(0, this.layoutsToReturn);
    }
}

// ===== CANVAS RENDERER =====

class LayoutRenderer {
    constructor(canvas) {
        this.canvas = canvas;
        this.ctx = canvas.getContext('2d');
        this.scale = CONFIG.CANVAS_SCALE;
        this.padding = CONFIG.CANVAS_PADDING;
        
        // Set canvas size
        this.canvas.width = CONFIG.SITE.width * this.scale + this.padding * 2;
        this.canvas.height = CONFIG.SITE.height * this.scale + this.padding * 2;
    }
    
    // Convert site coordinates to canvas coordinates
    toCanvas(x, y) {
        return {
            x: x * this.scale + this.padding,
            y: this.canvas.height - (y * this.scale + this.padding)  // Flip Y axis
        };
    }
    
    // Clear canvas
    clear() {
        this.ctx.fillStyle = '#1a1a2e';
        this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    }
    
    // Draw site boundary
    drawSiteBoundary() {
        const start = this.toCanvas(0, 0);
        const end = this.toCanvas(CONFIG.SITE.width, CONFIG.SITE.height);
        
        this.ctx.strokeStyle = 'rgba(255, 255, 255, 0.6)';
        this.ctx.lineWidth = 2;
        this.ctx.setLineDash([8, 4]);
        this.ctx.strokeRect(
            start.x,
            end.y,
            CONFIG.SITE.width * this.scale,
            CONFIG.SITE.height * this.scale
        );
        this.ctx.setLineDash([]);
    }
    
    // Draw plaza
    drawPlaza() {
        const pos = this.toCanvas(CONFIG.PLAZA.x, CONFIG.PLAZA.y + CONFIG.PLAZA.height);
        
        this.ctx.fillStyle = 'rgba(240, 173, 78, 0.3)';
        this.ctx.fillRect(
            pos.x,
            pos.y,
            CONFIG.PLAZA.width * this.scale,
            CONFIG.PLAZA.height * this.scale
        );
        
        this.ctx.strokeStyle = 'rgba(240, 173, 78, 0.8)';
        this.ctx.lineWidth = 2;
        this.ctx.strokeRect(
            pos.x,
            pos.y,
            CONFIG.PLAZA.width * this.scale,
            CONFIG.PLAZA.height * this.scale
        );
        
        // Label
        this.ctx.fillStyle = 'rgba(240, 173, 78, 0.9)';
        this.ctx.font = 'bold 12px Inter, sans-serif';
        this.ctx.textAlign = 'center';
        this.ctx.fillText(
            'PLAZA',
            pos.x + CONFIG.PLAZA.width * this.scale / 2,
            pos.y + CONFIG.PLAZA.height * this.scale / 2 + 4
        );
    }
    
    // Draw a building
    drawBuilding(building, index, hasViolation = false) {
        const pos = this.toCanvas(building.x, building.y + building.height);
        const w = building.width * this.scale;
        const h = building.height * this.scale;
        
        // Fill
        this.ctx.fillStyle = hasViolation 
            ? 'rgba(217, 83, 79, 0.7)' 
            : (building.type === 'A' ? 'rgba(74, 144, 217, 0.8)' : 'rgba(92, 184, 92, 0.8)');
        this.ctx.fillRect(pos.x, pos.y, w, h);
        
        // Border
        this.ctx.strokeStyle = hasViolation 
            ? '#d9534f' 
            : (building.type === 'A' ? '#4a90d9' : '#5cb85c');
        this.ctx.lineWidth = hasViolation ? 3 : 2;
        this.ctx.strokeRect(pos.x, pos.y, w, h);
        
        // Label
        this.ctx.fillStyle = '#ffffff';
        this.ctx.font = 'bold 14px Inter, sans-serif';
        this.ctx.textAlign = 'center';
        this.ctx.fillText(
            building.type,
            pos.x + w / 2,
            pos.y + h / 2 + 5
        );
    }
    
    // Draw violation indicator line between two buildings
    drawViolationLine(b1, b2, distance) {
        const c1 = this.toCanvas(b1.center.x, b1.center.y);
        const c2 = this.toCanvas(b2.center.x, b2.center.y);
        
        this.ctx.strokeStyle = 'rgba(217, 83, 79, 0.8)';
        this.ctx.lineWidth = 2;
        this.ctx.setLineDash([4, 4]);
        this.ctx.beginPath();
        this.ctx.moveTo(c1.x, c1.y);
        this.ctx.lineTo(c2.x, c2.y);
        this.ctx.stroke();
        this.ctx.setLineDash([]);
        
        // Distance label
        const midX = (c1.x + c2.x) / 2;
        const midY = (c1.y + c2.y) / 2;
        this.ctx.fillStyle = '#d9534f';
        this.ctx.font = 'bold 10px Inter, sans-serif';
        this.ctx.textAlign = 'center';
        this.ctx.fillText(`${distance.toFixed(1)}m`, midX, midY - 5);
    }
    
    // Render complete layout
    render(layout) {
        this.clear();
        this.drawSiteBoundary();
        this.drawPlaza();
        
        const violations = layout.getAllViolations();
        
        // Collect buildings with violations
        const violatingBuildings = new Set();
        
        // Rule 1 violations
        violations.rule1.forEach(v => violatingBuildings.add(v.buildingIndex));
        
        // Rule 3 violations
        violations.rule3.forEach(v => violatingBuildings.add(v.buildingIndex));
        
        // Rule 4 violations
        violations.rule4.forEach(v => violatingBuildings.add(v.buildingIndex));
        
        // Rule 5 violations
        violations.rule5.forEach(v => violatingBuildings.add(v.buildingIndex));
        
        // Rule 2 - draw violation lines and mark buildings
        violations.rule2.forEach(v => {
            violatingBuildings.add(v.buildings[0]);
            violatingBuildings.add(v.buildings[1]);
            this.drawViolationLine(
                layout.buildings[v.buildings[0]],
                layout.buildings[v.buildings[1]],
                v.distance
            );
        });
        
        // Draw buildings
        layout.buildings.forEach((building, index) => {
            this.drawBuilding(building, index, violatingBuildings.has(index));
        });
        
        // Draw scale indicator
        this.drawScale();
    }
    
    // Draw scale indicator
    drawScale() {
        const scaleLength = 20; // 20 meters
        const x = this.padding + 10;
        const y = this.canvas.height - this.padding + 15;
        const width = scaleLength * this.scale;
        
        this.ctx.strokeStyle = 'rgba(255, 255, 255, 0.6)';
        this.ctx.lineWidth = 2;
        this.ctx.beginPath();
        this.ctx.moveTo(x, y);
        this.ctx.lineTo(x + width, y);
        this.ctx.moveTo(x, y - 5);
        this.ctx.lineTo(x, y + 5);
        this.ctx.moveTo(x + width, y - 5);
        this.ctx.lineTo(x + width, y + 5);
        this.ctx.stroke();
        
        this.ctx.fillStyle = 'rgba(255, 255, 255, 0.6)';
        this.ctx.font = '10px Inter, sans-serif';
        this.ctx.textAlign = 'center';
        this.ctx.fillText(`${scaleLength}m`, x + width / 2, y + 15);
    }
}

// ===== UI CONTROLLER =====

class UIController {
    constructor() {
        // Get DOM elements
        this.populationSlider = document.getElementById('populationSize');
        this.generationsSlider = document.getElementById('generations');
        this.mutationRateSlider = document.getElementById('mutationRate');
        this.layoutCountSlider = document.getElementById('layoutCount');
        
        this.populationValue = document.getElementById('populationSizeValue');
        this.generationsValue = document.getElementById('generationsValue');
        this.mutationRateValue = document.getElementById('mutationRateValue');
        this.layoutCountValue = document.getElementById('layoutCountValue');
        
        this.generateBtn = document.getElementById('generateBtn');
        this.progressContainer = document.getElementById('progressContainer');
        this.progressFill = document.getElementById('progressFill');
        this.progressText = document.getElementById('progressText');
        this.layoutsGrid = document.getElementById('layoutsGrid');
        
        this.init();
    }
    
    init() {
        // Bind slider updates
        this.populationSlider.addEventListener('input', () => {
            this.populationValue.textContent = this.populationSlider.value;
        });
        
        this.generationsSlider.addEventListener('input', () => {
            this.generationsValue.textContent = this.generationsSlider.value;
        });
        
        this.mutationRateSlider.addEventListener('input', () => {
            this.mutationRateValue.textContent = parseFloat(this.mutationRateSlider.value).toFixed(2);
        });
        
        this.layoutCountSlider.addEventListener('input', () => {
            this.layoutCountValue.textContent = this.layoutCountSlider.value;
        });
        
        // Bind generate button
        this.generateBtn.addEventListener('click', () => this.generateLayouts());
    }
    
    async generateLayouts() {
        // Disable button
        this.generateBtn.disabled = true;
        this.progressContainer.classList.remove('hidden');
        
        // Get parameters
        const options = {
            populationSize: parseInt(this.populationSlider.value),
            generations: parseInt(this.generationsSlider.value),
            mutationRate: parseFloat(this.mutationRateSlider.value),
            layoutsToReturn: parseInt(this.layoutCountSlider.value),
            onProgress: (progress, message) => {
                this.progressFill.style.width = `${progress * 100}%`;
                this.progressText.textContent = message;
            }
        };
        
        // Generate layouts
        const generator = new LayoutGenerator(options);
        const layouts = await generator.generate();
        
        // Display layouts
        this.displayLayouts(layouts);
        
        // Re-enable button
        this.generateBtn.disabled = false;
        this.progressContainer.classList.add('hidden');
    }
    
    displayLayouts(layouts) {
        this.layoutsGrid.innerHTML = '';
        
        layouts.forEach((layout, index) => {
            const card = this.createLayoutCard(layout, index + 1);
            this.layoutsGrid.appendChild(card);
        });
    }
    
    createLayoutCard(layout, number) {
        const card = document.createElement('div');
        card.className = 'layout-card';
        
        const violations = layout.getViolationCounts();
        const isValid = violations.total === 0;
        
        // Header
        const header = document.createElement('div');
        header.className = 'layout-card-header';
        header.innerHTML = `
            <span class="layout-title">Layout #${number}</span>
            <span class="layout-badge ${isValid ? 'badge-valid' : 'badge-invalid'}">
                ${isValid ? '✅ All Rules Satisfied' : `❌ ${violations.total} Violation${violations.total > 1 ? 's' : ''}`}
            </span>
        `;
        
        // Canvas container
        const canvasContainer = document.createElement('div');
        canvasContainer.className = 'layout-canvas-container';
        
        const canvas = document.createElement('canvas');
        canvas.className = 'layout-canvas';
        canvasContainer.appendChild(canvas);
        
        // Render layout
        const renderer = new LayoutRenderer(canvas);
        renderer.render(layout);
        
        // Stats
        const stats = document.createElement('div');
        stats.className = 'layout-stats';
        stats.innerHTML = `
            <div class="stats-grid">
                <div class="stat-item">
                    <div class="stat-value">${layout.towerACounts}</div>
                    <div class="stat-label">Tower A</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">${layout.towerBCounts}</div>
                    <div class="stat-label">Tower B</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">${layout.totalArea.toLocaleString()}</div>
                    <div class="stat-label">Total Area (m²)</div>
                </div>
            </div>
            <div class="rules-status">
                <h4>Rule Status</h4>
                <div class="rules-list">
                    ${this.createRuleTags(violations)}
                </div>
            </div>
        `;
        
        card.appendChild(header);
        card.appendChild(canvasContainer);
        card.appendChild(stats);
        
        return card;
    }
    
    createRuleTags(violations) {
        const rules = [
            { num: 1, name: 'Inside Site', count: violations.rule1 },
            { num: 2, name: 'Building Dist', count: violations.rule2 },
            { num: 3, name: 'Boundary Dist', count: violations.rule3 },
            { num: 4, name: 'Neighbor Mix', count: violations.rule4 },
            { num: 5, name: 'No Plaza Overlap', count: violations.rule5 }
        ];
        
        return rules.map(rule => `
            <span class="rule-tag ${rule.count === 0 ? 'rule-pass' : 'rule-fail'}">
                R${rule.num}: ${rule.name} ${rule.count === 0 ? '✓' : `✗(${rule.count})`}
            </span>
        `).join('');
    }
}

// ===== INITIALIZATION =====

document.addEventListener('DOMContentLoaded', () => {
    new UIController();
});
