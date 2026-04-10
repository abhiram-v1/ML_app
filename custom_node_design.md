we want a full customisable node system for our app, that works like a python library but the code is still written in python, we should write a engine to parse the python code something like give below to real python code that runs like every other node. 


example python code:

from ml_app import node

@node(
    type="xgboost",
    inputs=["train_df"],
    outputs=["model"],
    params=["target", "learning_rate", "max_depth"],
    options=["tuning", "save_model"]
)
def xgboost_node(train_df, params, options):
    import xgboost as xgb
    
    X = train_df.drop(params["target"], axis=1)
    y = train_df[params["target"]]

    model = xgb.XGBRegressor(
        learning_rate=params["learning_rate"],
        max_depth=params["max_depth"]
    )

    if options["tuning"]:
        from sklearn.model_selection import GridSearchCV
        model = GridSearchCV(model, {"max_depth": [3, 5]}, cv=3)

    model.fit(X, y)

    if options["save_model"]:
        import joblib
        joblib.dump(model, "model.pkl")

    return {"model": model}


    it should be as felxible as possible - i can call built in nodes in the middle and connect them my preffered custom code,

    for example:
    if i want to write a code so that it by default uses built in scatter plot but i also wanna pass the data into next ml node, i can just call the scatter plot and pass the data into it first and then using output port i can connect to the ML nodes.

    its just an example, you get the rough idea of what i mean.


so we should write a engine to parse the node and then connect with the real app source code in pipelines, without issue. 

i wanna write the engine in python.

there is already a sdk system in the app but its not what i planned, to i need complete removal of it and write this new one.


the conclusion is that this system should work like a python library thats only made for the app or a dedicated python lib only written for the app