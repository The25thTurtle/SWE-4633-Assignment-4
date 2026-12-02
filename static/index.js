const form = document.getElementById("upload-form");
const imageInput = document.getElementById("image");
const result = document.getElementById("result");

form.addEventListener("submit", async function(event) {
    event.preventDefault();

    const file = imageInput.files[0];

    if (!file) {
        result.textContent = "Please select an image.";
        return;
    }

    const formData = new FormData();
    formData.append("image", file);

    result.textContent = "Predicting..."

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        if (!response.ok) {
            throw new Error("Predicition failed")
        }

        const data = await response.json();

        result.textContent =
            "Prediction: " +data.label+
            " | Confidence: " +(data.confidence * 100).toFixed(2) + "%";
    }

    catch (error) {
        result.textContent = "Couldn't connect to the server.";
        console.error(error);
    }
});