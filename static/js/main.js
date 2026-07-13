// Main Application JavaScript
class MLShowcaseApp {
    constructor() {
        this.currentAlgorithm = null;
        this.currentDataset = null;
        this.currentProblemType = null;
        this.initializeApp();
    }

    initializeApp() {
        this.bindEvents();
        this.loadDatasets();
        this.setupParameterPanel();
    }

    bindEvents() {
        // Dataset selection
        document.getElementById('datasetSelect').addEventListener('change', (e) => {
            this.currentDataset = e.target.value;
            this.updateProblemTypeFromDataset();
        });

        // Problem type selection
        document.getElementById('problemType').addEventListener('change', (e) => {
            this.currentProblemType = e.target.value;
            this.loadAlgorithms();
        });

        // Algorithm selection
        document.getElementById('algorithmSelect').addEventListener('change', (e) => {
            this.currentAlgorithm = e.target.value;
            this.loadParameters();
            this.updateTrainButton();
        });

        // Train button
        document.getElementById('trainBtn').addEventListener('click', () => {
            this.trainModel();
        });

        // Reset button
        document.getElementById('resetBtn').addEventListener('click', () => {
            this.resetApp();
        });
    }

    async loadDatasets() {
        try {
            const response = await fetch('/api/datasets');
            const datasets = await response.json();
            
            const select = document.getElementById('datasetSelect');
            select.innerHTML = '<option value="">Select Dataset</option>';
            
            datasets.forEach(dataset => {
                const option = document.createElement('option');
                option.value = dataset.id;
                option.textContent = `${dataset.name} (${dataset.type})`;
                select.appendChild(option);
            });
        } catch (error) {
            this.showError('Failed to load datasets');
        }
    }

    async loadAlgorithms() {
        if (!this.currentProblemType) return;

        try {
            const response = await fetch(`/api/algorithms?type=${this.currentProblemType}`);
            const algorithms = await response.json();
            
            const select = document.getElementById('algorithmSelect');
            select.innerHTML = '<option value="">Select Algorithm</option>';
            select.disabled = false;
            
            algorithms.forEach(algorithm => {
                const option = document.createElement('option');
                option.value = algorithm.id;
                option.textContent = algorithm.name;
                select.appendChild(option);
            });
        } catch (error) {
            this.showError('Failed to load algorithms');
        }
    }

    async loadParameters() {
        if (!this.currentAlgorithm) return;

        try {
            const response = await fetch(`/api/parameters?algorithm=${this.currentAlgorithm}`);
            const parameters = await response.json();
            
            const panel = document.getElementById('parameterPanel');
            
            if (parameters.length === 0) {
                panel.innerHTML = '<p class="text-muted mb-0">No parameters to configure</p>';
                return;
            }
            
            let html = '';
            parameters.forEach(param => {
                html += `
                    <div class="parameter-group">
                        <div class="parameter-label">${param.name}</div>
                        <input type="${param.type}" 
                               class="form-control parameter-input"
                               name="${param.name}"
                               value="${param.default}"
                               min="${param.min || ''}"
                               max="${param.max || ''}"
                               step="${param.step || '1'}">
                    </div>
                `;
            });
            
            panel.innerHTML = html;
        } catch (error) {
            console.error('Failed to load parameters:', error);
        }
    }

    async trainModel() {
        if (!this.currentAlgorithm || !this.currentDataset) {
            this.showError('Please select dataset and algorithm');
            return;
        }

        this.showLoading(true);
        
        try {
            const parameters = this.getParameters();
            
            const response = await fetch('/api/train', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    algorithm: this.currentAlgorithm,
                    parameters: parameters,
                    dataset: this.currentDataset
                })
            });

            const results = await response.json();
            
            if (results.error) {
                this.showError(results.error);
            } else {
                this.displayResults(results);
            }
        } catch (error) {
            this.showError('Training failed: ' + error.message);
        } finally {
            this.showLoading(false);
        }
    }

    getParameters() {
        const parameters = {};
        const inputs = document.querySelectorAll('.parameter-input');
        
        inputs.forEach(input => {
            if (input.type === 'number') {
                parameters[input.name] = parseFloat(input.value);
            } else {
                parameters[input.name] = input.value;
            }
        });
        
        return parameters;
    }

    displayResults(results) {
        this.hideWelcomeMessage();
        this.displayMetrics(results);
        this.displayVisualizations(results.visualizations || {});
    }

    displayMetrics(results) {
        const metricsDisplay = document.getElementById('metricsDisplay');
        metricsDisplay.innerHTML = '';
        
        // Remove visualization-specific data
        const { visualizations, model, ...metrics } = results;
        
        Object.entries(metrics).forEach(([key, value]) => {
            if (typeof value === 'object') return; // Skip complex objects
            
            const metricCard = this.createMetricCard(key, value);
            metricsDisplay.appendChild(metricCard);
        });
        
        document.getElementById('metricsSection').classList.remove('d-none');
    }

    createMetricCard(key, value) {
        const col = document.createElement('div');
        col.className = 'col-md-3 col-6 mb-3';
        
        const formattedKey = key.replace(/_/g, ' ').toUpperCase();
        const formattedValue = typeof value === 'number' ? value.toFixed(6) : value;

        col.innerHTML = `
            <div class="card metric-card h-100">
                <div class="card-body text-center">
                    <div class="metric-label">${formattedKey}</div>
                    <div class="metric-value" title="${typeof value === 'number' ? value : ''}">${formattedValue}</div>
                </div>
            </div>
        `;
        
        return col;
    }

    displayVisualizations(visualizations) {
        const vizContainer = document.getElementById('visualizations');
        vizContainer.innerHTML = '';
        
        Object.entries(visualizations).forEach(([key, value]) => {
            const vizCard = this.createVisualizationCard(key, value);
            vizContainer.appendChild(vizCard);
        });
        
        document.getElementById('visualizationsSection').classList.remove('d-none');
    }

    createVisualizationCard(key, base64Image) {
        const col = document.createElement('div');
        col.className = 'col-lg-6 col-12 mb-4';
        
        const formattedKey = key.replace(/_/g, ' ').toUpperCase();
        
        col.innerHTML = `
            <div class="card">
                <div class="card-body">
                    <h6 class="card-title">${formattedKey}</h6>
                    <img src="data:image/png;base64,${base64Image}" 
                         class="img-fluid viz-image" 
                         alt="${key} visualization">
                </div>
            </div>
        `;
        
        return col;
    }

    hideWelcomeMessage() {
        const welcomeMsg = document.querySelector('#resultsContainer .card:first-child');
        if (welcomeMsg) {
            welcomeMsg.classList.add('d-none');
        }
    }

    showLoading(show) {
        const loading = document.getElementById('loadingIndicator');
        const results = document.getElementById('resultsContainer');
        
        if (show) {
            loading.classList.remove('d-none');
            results.classList.add('d-none');
        } else {
            loading.classList.add('d-none');
            results.classList.remove('d-none');
        }
    }

    showError(message) {
        // Simple error display - you can enhance this with a proper modal/toast
        alert('Error: ' + message);
    }

    updateProblemTypeFromDataset() {
        // This would require additional dataset metadata
        // For now, we'll keep it simple
    }

    updateTrainButton() {
        const btn = document.getElementById('trainBtn');
        btn.disabled = !(this.currentAlgorithm && this.currentDataset);
    }

    resetApp() {
        // Reset form elements
        document.getElementById('datasetSelect').selectedIndex = 0;
        document.getElementById('problemType').selectedIndex = 0;
        document.getElementById('algorithmSelect').selectedIndex = 0;
        document.getElementById('algorithmSelect').disabled = true;
        document.getElementById('trainBtn').disabled = true;
        
        // Reset results
        document.getElementById('metricsSection').classList.add('d-none');
        document.getElementById('visualizationsSection').classList.add('d-none');
        
        // Show welcome message
        const welcomeMsg = document.querySelector('#resultsContainer .card:first-child');
        if (welcomeMsg) {
            welcomeMsg.classList.remove('d-none');
        }
        
        // Reset current values
        this.currentAlgorithm = null;
        this.currentDataset = null;
        this.currentProblemType = null;
    }

    setupParameterPanel() {
        // Additional parameter panel setup if needed
    }
}

// Initialize the application when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    new MLShowcaseApp();
});
