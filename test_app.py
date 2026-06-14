from flask import Flask, render_template
app = Flask(__name__)

@app.route("/")
def test():
    return "<h1>✅ 成功！网页能打开了！</h1>"

@app.route("/login")
def login():
    return render_template("login.html")

    # 改成
if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8000)