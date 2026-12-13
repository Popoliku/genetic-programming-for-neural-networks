
from tensorflow import keras

def train(model, x_train, y_train, epochs=40, batch_size=32, lr=0.001, verbose=0, validation_split=0.2):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss='categorical_crossentropy', metrics=['accuracy'], run_eagerly=True)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor='val_accuracy', factor=0.1, patience=5, min_lr=1e-8),
        keras.callbacks.TerminateOnNaN(),
    ]
    return model.fit(x_train, y_train, epochs=epochs, batch_size=batch_size, verbose=verbose, callbacks=callbacks, validation_split=validation_split)

def fitness(model, x_train, y_train, epochs=40, batch_size=32, lr=0.001, verbose=0, validation_split=0.2):
    history = train(model, x_train, y_train, epochs=epochs, batch_size=batch_size, lr=lr, verbose=verbose, validation_split=validation_split)
    return 1-max(history.history['val_accuracy'])