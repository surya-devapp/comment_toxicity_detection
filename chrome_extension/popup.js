document.addEventListener('DOMContentLoaded', async () => {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (tab) {
    chrome.scripting.executeScript(
      { target: { tabId: tab.id }, func: () => window.getSelection().toString() },
      (results) => {
        if (results && results[0] && results[0].result) {
          const selectedText = results[0].result.trim();
          if (selectedText) {
            document.getElementById('inputText').value = selectedText;
            document.getElementById('analyzeBtn').click();
          }
        }
      }
    );
  }
});

document.getElementById('analyzeBtn').addEventListener('click', async () => {
  const text = document.getElementById('inputText').value;
  if (!text) return;

  const btn = document.getElementById('analyzeBtn');
  const loader = document.getElementById('loader');
  const resultDiv = document.getElementById('result');
  const statusEl = document.getElementById('statusText');
  const scoresEl = document.getElementById('scores');

  // UI state
  btn.disabled = true;
  loader.classList.remove('hidden');
  resultDiv.classList.add('hidden');
  scoresEl.innerHTML = '';

  try {
    const response = await fetch('http://127.0.0.1:8000/predict', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        text: text,
        safe_t: 0.4,
        toxic_t: 0.7,
        mask_entities: true
      })
    });

    if (!response.ok) throw new Error('API Error');
    const data = await response.json();

    // Populate Results
    statusEl.textContent = data.status;
    statusEl.className = data.status.includes('Safe') ? 'safe' : (data.status.includes('Toxic') ? 'toxic' : 'review');
    
    for (const [key, val] of Object.entries(data.probabilities)) {
      const row = document.createElement('div');
      row.className = 'score-row';
      row.innerHTML = `<span>${key}</span><span>${(val * 100).toFixed(1)}%</span>`;
      scoresEl.appendChild(row);
    }

    resultDiv.classList.remove('hidden');
  } catch (err) {
    statusEl.textContent = 'Error: Ensure FastAPI is running locally.';
    statusEl.className = 'toxic';
    resultDiv.classList.remove('hidden');
  } finally {
    btn.disabled = false;
    loader.classList.add('hidden');
  }
});
