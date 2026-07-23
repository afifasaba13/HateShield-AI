// ==========================
// DOM Elements
// ==========================

const textInput = document.getElementById("text-input");
const predictBtn = document.getElementById("predict-btn");
const clearBtn = document.getElementById("clear-btn");
const resultDiv = document.getElementById("result");
const charCount = document.getElementById("char-count");

// ==========================
// Character Counter
// ==========================

textInput.addEventListener("input", () => {
    charCount.textContent = `Characters: ${textInput.value.length}`;
});

// ==========================
// Clear Button
// ==========================

clearBtn.addEventListener("click", () => {

    textInput.value = "";
    charCount.textContent = "Characters: 0";

    resultDiv.innerHTML = `
        <p class="placeholder">
            Your prediction will appear here.
        </p>
    `;

});

// ==========================
// Analyze Button
// ==========================

predictBtn.addEventListener("click", async () => {

    const text = textInput.value.trim();

    if (text === "") {
        alert("Please enter some text.");
        return;
    }

    // Loading State

    predictBtn.disabled = true;
    predictBtn.innerHTML = "⏳ Analyzing...";

    resultDiv.innerHTML = `
        <p>Analyzing your text...</p>
    `;

    try {

        const response = await fetch("/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                text: text
            })

        });

        const data = await response.json();

        if (data.error) {

            resultDiv.innerHTML = `
                <p>${data.error}</p>
            `;

            return;

        }

        // ==========================
        // Prediction Badge
        // ==========================

        let badgeClass = "";
        let emoji = "";

        if (data.prediction === "Neutral") {

            badgeClass = "safe";
            emoji = "🟢";

        }
        else if (data.prediction === "Offensive Language") {

            badgeClass = "offensive";
            emoji = "🟠";

        }
        else {

            badgeClass = "hate";
            emoji = "🔴";

        }

        // ==========================
        // Show Result
        // ==========================

        resultDiv.innerHTML = `

            <div class="badge ${badgeClass}">
                ${emoji} ${data.prediction}
            </div>

            <h3>Confidence</h3>

            <div class="progress">
                <div class="progress-fill" id="confidence-bar"></div>
            </div>

            <p><strong>${data.confidence}%</strong></p>

            <hr style="margin:25px 0; opacity:.3;">

            <h3>Class Probabilities</h3>

            <p>🟢 Neutral : ${data.probabilities["Neutral"]}%</p>

            <div class="progress">
                <div class="progress-fill" id="neutral-bar"></div>
            </div>

            <p>🟠 Offensive Language : ${data.probabilities["Offensive Language"]}%</p>

            <div class="progress">
                <div class="progress-fill" id="offensive-bar"></div>
            </div>

            <p>🔴 Hate Speech : ${data.probabilities["Hate Speech"]}%</p>

            <div class="progress">
                <div class="progress-fill" id="hate-bar"></div>
            </div>

        `;

        // ==========================
        // Animate Progress Bars
        // ==========================

        setTimeout(() => {

            document.getElementById("confidence-bar").style.width =
                data.confidence + "%";

            document.getElementById("neutral-bar").style.width =
                data.probabilities["Neutral"] + "%";

            document.getElementById("offensive-bar").style.width =
                data.probabilities["Offensive Language"] + "%";

            document.getElementById("hate-bar").style.width =
                data.probabilities["Hate Speech"] + "%";

        }, 100);

    }

    catch (error) {

        console.error(error);

        resultDiv.innerHTML = `
            <p style="color:red;">
                ❌ Something went wrong. Please try again.
            </p>
        `;

    }

    finally {

        predictBtn.disabled = false;
        predictBtn.innerHTML = "🔍 Analyze Text";

    }

});