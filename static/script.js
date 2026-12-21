
document.addEventListener("DOMContentLoaded", function () {
    const form = document.querySelector(".form-card");
    const button = document.querySelector(".predict-btn");

    form.addEventListener("submit", function () {
        button.textContent = "Predicting...";
        button.disabled = true;
    });
});
