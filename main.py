from flask import Flask
from web.routers import create_routers

app = Flask(__name__)
create_routers(app)

if __name__ == "__main__":
    app.run(debug=True)
