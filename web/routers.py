import os.path
from http import HTTPStatus

from PIL import Image
from flask import render_template, request, Response, jsonify

from transfer_learning.model_operations import AITools
from transfer_learning.train import train_model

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

    # TODO: добавить извлечение вероятностей по каждому классу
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

        content = {
            "most_probable_class": class_prediction,
            "unripe": 0.25,
            "rotten": 0.25,
            "fresh": 0.5,
        }

        return jsonify(
            status=HTTPStatus.OK, mimetype="application/json", response=content
        )

    def create_upload_path(file_name):
        return f"static/uploads/{file_name}"
