from http import HTTPStatus

from PIL import Image
from flask import render_template, request, Response


def create_routers(app):
    @app.route("/ping")
    def ping():
        return "Hello, world!"

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.post("/save_image")
    def predict():
        file = request.files.get("file")
        name = file.filename
        image = Image.open(file.stream)
        image.save(f"static/uploads/{name}")
        return Response(status=HTTPStatus.OK)
