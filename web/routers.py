import os.path
from http import HTTPStatus
from typing import Any

from PIL import Image
from flask import render_template, request, Response, jsonify

from transfer_learning.data_preparation import classes_labels
from transfer_learning.model_operations import AITools
from transfer_learning.train import train_model
from web.fruit_categories import get_fruit_category_translation

model_convnet = train_model()


def create_routers(app):
    @app.route("/ping")
    def ping():
        return "Hello, world!"

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.post("/save_image")
    def save_image():
        file = request.files.get("file")
        name = getattr(file, "filename", None)
        stream = getattr(file, "stream", None)

        if name is None or stream is None:
            return Response(status=HTTPStatus.BAD_REQUEST)

        image = Image.open(stream)
        image.save(create_upload_path(name))
        return Response(status=HTTPStatus.OK)

    @app.post("/predict")
    def predict():
        file = request.files.get("file")
        name = getattr(file, "filename", None)

        if name is None:
            return Response(status=HTTPStatus.BAD_REQUEST)

        file_path = create_upload_path(name)

        if not os.path.exists(file_path):
            return Response(status=HTTPStatus.NOT_FOUND)

        class_prediction = AITools.get_most_probable_class(
            image_path=file_path, model=model_convnet
        )

        probabilities = AITools.get_probabilities_prediction(
            image_path=file_path, model=model_convnet
        ).tolist()[0]

        result_prediction = create_result_prediction(
            class_prediction=class_prediction,
            probabilities=probabilities,
        )

        return jsonify(
            status=HTTPStatus.OK,
            mimetype="application/json",
            response=result_prediction,
        )

    def create_upload_path(file_name: str) -> str:
        return f"static/uploads/{file_name}"

    def create_result_prediction(
        class_prediction: str, probabilities: list
    ) -> dict[str, Any]:
        content = {
            "most_probable_class": get_fruit_category_translation(class_prediction)
        }

        for i, class_label in enumerate(classes_labels):
            content[class_label] = probabilities[i]

        return content
