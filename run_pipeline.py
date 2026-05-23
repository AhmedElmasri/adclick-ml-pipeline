from src.train import parse_args, run_training_pipeline


if __name__ == "__main__":
    args = parse_args()

    _, metadata = run_training_pipeline(
        model_option=args.model,
        data_path=args.data_path,
        test_size=args.test_size,
        cv=args.cv,
        run_eda=not args.skip_eda,
    )

    print("Training pipeline completed successfully.")
    print(f"Best model: {metadata['best_model_name']}")
    print(f"Best test accuracy: {metadata['best_test_accuracy']:.4f}")
    print(f"Saved model path: {metadata['best_model_path']}")
