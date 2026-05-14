document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const previewContainer = document.getElementById('preview-container');
    const imagePreview = document.getElementById('image-preview');
    const analyzeBtn = document.getElementById('analyze-btn');
    
    const awaitingEl = document.getElementById('awaiting');
    const loadingEl = document.getElementById('loading');
    const resultsContainer = document.getElementById('results-container');
    const errorMsg = document.getElementById('error-msg');
    
    const predLabel = document.getElementById('pred-label');
    const predConfidence = document.getElementById('pred-confidence');
    const barsContainer = document.getElementById('bars-container');

    let selectedFile = null;

    // Handle drag and drop
    dropZone.addEventListener('click', () => fileInput.click());

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        
        if (e.dataTransfer.files.length) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length) {
            handleFile(fileInput.files[0]);
        }
    });

    function handleFile(file) {
        if (!file.type.match('image.*')) {
            showError('Please select an image file (JPEG/PNG)');
            return;
        }

        selectedFile = file;
        const reader = new FileReader();
        
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            dropZone.style.display = 'none';
            previewContainer.style.display = 'block';
            
            // Reset results
            resultsContainer.style.display = 'none';
            errorMsg.style.display = 'none';
            awaitingEl.style.display = 'block';
        };
        
        reader.readAsDataURL(file);
    }

    analyzeBtn.addEventListener('click', async () => {
        if (!selectedFile) return;

        // UI State: Loading
        awaitingEl.style.display = 'none';
        resultsContainer.style.display = 'none';
        errorMsg.style.display = 'none';
        loadingEl.style.display = 'flex';

        const formData = new FormData();
        formData.append('file', selectedFile);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Failed to analyze image');
            }

            // Update UI with results
            predLabel.textContent = data.label;
            predConfidence.textContent = `${(data.confidence * 100).toFixed(1)}% Confidence`;

            // Build bars
            barsContainer.innerHTML = '';
            for (const [weather, prob] of Object.entries(data.detailed_probs)) {
                const percentage = (prob * 100).toFixed(1);
                
                const row = document.createElement('div');
                row.className = 'bar-row';
                
                row.innerHTML = `
                    <div class="bar-label">${weather}</div>
                    <div class="bar-track">
                        <div class="bar-fill" style="width: 0%"></div>
                    </div>
                    <div class="bar-value">${percentage}%</div>
                `;
                
                barsContainer.appendChild(row);
                
                // Animate bar fill after a tiny delay
                setTimeout(() => {
                    row.querySelector('.bar-fill').style.width = `${percentage}%`;
                }, 50);
            }

            // UI State: Success
            loadingEl.style.display = 'none';
            resultsContainer.style.display = 'block';

        } catch (err) {
            // UI State: Error
            loadingEl.style.display = 'none';
            showError(err.message);
        }
    });

    function showError(msg) {
        errorMsg.textContent = msg;
        errorMsg.style.display = 'block';
        awaitingEl.style.display = 'none';
    }
});
