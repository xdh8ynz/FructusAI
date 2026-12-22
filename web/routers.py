import os.path
from http import HTTPStatus

from PIL import Image
from flask import render_template, request, Response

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

        return Response(
            status=HTTPStatus.OK, mimetype="text/plain", response=class_prediction
        )

    def create_upload_path(file_name):
        return f"static/uploads/{file_name}"
