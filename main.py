from transfer_learning.train import train_model
from flask import Flask
from web.routers import create_routers

app = Flask(__name__)
create_routers(app)

if __name__ == "__main__":
    model_convnet = train_model()

    app.run(debug=True)
